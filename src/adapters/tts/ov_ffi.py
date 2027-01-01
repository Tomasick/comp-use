"""Exact Python `ctypes` bindings for `omnivoice.cpp` C99 public ABI (OV_ABI_VERSION=4)."""

from __future__ import annotations

import ctypes
import json
import struct
import wave
from pathlib import Path

OV_ABI_VERSION = 4
OV_STATUS_OK = 0
OV_STATUS_CANCELLED = -5
SAMPLE_RATE = 24000
MAX_REF_WARN_S = 10.0

OV_CANCEL_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)
OV_CHUNK_CB = ctypes.CFUNCTYPE(
    ctypes.c_bool, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_void_p
)
OV_LOG_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


class OvAudio(ctypes.Structure):
    """Mirror of C `struct ov_audio`."""

    _fields_ = (
        ("samples", ctypes.POINTER(ctypes.c_float)),
        ("n_samples", ctypes.c_int),
        ("sample_rate", ctypes.c_int),
        ("channels", ctypes.c_int),
    )


class OvInitParams(ctypes.Structure):
    """Mirror of C `struct ov_init_params`."""

    _fields_ = (
        ("abi_version", ctypes.c_int),
        ("model_path", ctypes.c_char_p),
        ("codec_path", ctypes.c_char_p),
        ("use_fa", ctypes.c_bool),
        ("clamp_fp16", ctypes.c_bool),
        ("device", ctypes.c_char_p),
    )


class OvTtsParams(ctypes.Structure):
    """Mirror of C `struct ov_tts_params`."""

    _fields_ = (
        ("abi_version", ctypes.c_int),
        ("text", ctypes.c_char_p),
        ("lang", ctypes.c_char_p),
        ("instruct", ctypes.c_char_p),
        ("T_override", ctypes.c_int),
        ("chunk_duration_sec", ctypes.c_float),
        ("chunk_threshold_sec", ctypes.c_float),
        ("denoise", ctypes.c_bool),
        ("preprocess_prompt", ctypes.c_bool),
        ("mg_num_step", ctypes.c_int),
        ("mg_guidance_scale", ctypes.c_float),
        ("mg_t_shift", ctypes.c_float),
        ("mg_layer_penalty_factor", ctypes.c_float),
        ("mg_position_temperature", ctypes.c_float),
        ("mg_class_temperature", ctypes.c_float),
        ("mg_seed", ctypes.c_uint64),
        ("ref_audio_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("ref_T", ctypes.c_int),
        ("ref_audio_24k", ctypes.POINTER(ctypes.c_float)),
        ("ref_n_samples", ctypes.c_int),
        ("ref_text", ctypes.c_char_p),
        ("dump_dir", ctypes.c_char_p),
        ("cancel", OV_CANCEL_CB),
        ("cancel_user_data", ctypes.c_void_p),
        ("on_chunk", OV_CHUNK_CB),
        ("on_chunk_user_data", ctypes.c_void_p),
        ("postproc", ctypes.c_bool),
    )


class OvVoiceRef(ctypes.Structure):
    """Mirror of C `struct ov_voice_ref`."""

    _fields_ = (
        ("ref_codes", ctypes.POINTER(ctypes.c_int32)),
        ("ref_T", ctypes.c_int),
        ("num_codebooks", ctypes.c_int),
    )


def load_omnivoice_lib(lib_path: Path) -> ctypes.CDLL:
    """Load `libomnivoice.so` / `.dll` and attach exact C99 prototypes."""
    lib = ctypes.CDLL(str(lib_path))
    lib.ov_version.argtypes = []
    lib.ov_version.restype = ctypes.c_char_p
    lib.ov_last_error.argtypes = []
    lib.ov_last_error.restype = ctypes.c_char_p
    lib.ov_log_set.argtypes = [OV_LOG_CB, ctypes.c_void_p]
    lib.ov_log_set.restype = None
    lib.ov_init_default_params.argtypes = [ctypes.POINTER(OvInitParams)]
    lib.ov_init_default_params.restype = None
    lib.ov_init.argtypes = [ctypes.POINTER(OvInitParams)]
    lib.ov_init.restype = ctypes.c_void_p
    lib.ov_free.argtypes = [ctypes.c_void_p]
    lib.ov_free.restype = None
    lib.ov_tts_default_params.argtypes = [ctypes.POINTER(OvTtsParams)]
    lib.ov_tts_default_params.restype = None
    lib.ov_synthesize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(OvTtsParams),
        ctypes.POINTER(OvAudio),
    ]
    lib.ov_synthesize.restype = ctypes.c_int
    lib.ov_audio_free.argtypes = [ctypes.POINTER(OvAudio)]
    lib.ov_audio_free.restype = None
    lib.ov_extract_voice_ref.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(OvVoiceRef),
    ]
    lib.ov_extract_voice_ref.restype = ctypes.c_int
    lib.ov_voice_ref_free.argtypes = [ctypes.POINTER(OvVoiceRef)]
    lib.ov_voice_ref_free.restype = None
    return lib


def float_to_s16le(samples: list[float]) -> bytes:
    """Convert mono float32 samples in `[-1, 1]` to little-endian s16 PCM bytes."""
    clipped = (max(-1.0, min(1.0, s)) for s in samples)
    return struct.pack(f"<{len(samples)}h", *(round(s * 32767.0) for s in clipped))


def prepare_pcm_s16le(samples: list[float], *, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Normalize peak gently and apply an 8 ms anti-click micro-fade (preserves edge syllables)."""
    if not samples:
        return b""
    peak = max(abs(s) for s in samples)
    gain = min(4.0, 0.65 / peak) if peak > 1e-4 else 1.0
    out = [s * gain for s in samples]
    fade_n = min(sample_rate * 8 // 1000, len(out) // 2)
    if fade_n > 1:
        denom = float(fade_n - 1)
        for idx in range(fade_n):
            ramp = idx / denom
            out[idx] *= ramp
            out[-(idx + 1)] *= ramp
    return float_to_s16le(out)


def _decode_pcm_frames(raw: bytes, sampwidth: int, channels: int) -> list[float]:
    if sampwidth == 2:
        ints = struct.unpack(f"<{len(raw) // 2}h", raw)
        floats = [v / 32768.0 for v in ints]
    elif sampwidth == 1:
        floats = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 4:
        ints = struct.unpack(f"<{len(raw) // 4}i", raw)
        floats = [v / 2147483648.0 for v in ints]
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes (use 16-bit PCM)")
    if channels == 1:
        return floats
    return [
        sum(floats[idx : idx + channels]) / channels
        for idx in range(0, len(floats) - channels + 1, channels)
    ]


def _resample_linear(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    if src_rate == dst_rate or not samples:
        return samples
    out_len = max(1, round(len(samples) * dst_rate / src_rate))
    scale = (len(samples) - 1) / max(1, out_len - 1)
    out: list[float] = []
    for i in range(out_len):
        pos = i * scale
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def read_wav_mono_24k(path: Path) -> tuple[list[float], float]:
    """Read a PCM WAV file as mono 24 kHz float32 samples and return `(samples, duration_s)`."""
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    mono = _decode_pcm_frames(raw, sampwidth, channels)
    resampled = _resample_linear(mono, rate, SAMPLE_RATE)
    duration_s = n_frames / max(1, rate)
    return resampled, duration_s


def read_ovref_cache(
    cache_path: Path, ref_audio: Path, codec_name: str
) -> tuple[bytes, int] | None:
    """Load cached raw `int32` voice codes if sidecar metadata matches `ref_audio` and codec."""
    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")
    if not (cache_path.is_file() and meta_path.is_file()):
        return None
    try:
        stat = ref_audio.stat()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        meta.get("size") != stat.st_size
        or meta.get("mtime_ns") != stat.st_mtime_ns
        or meta.get("codec") != codec_name
    ):
        return None
    ref_t = int(meta.get("ref_T", 0))
    if ref_t <= 0:
        return None
    return cache_path.read_bytes(), ref_t


def write_ovref_cache(
    cache_path: Path, ref_audio: Path, codec_name: str, codes_bytes: bytes, ref_t: int
) -> None:
    """Persist extracted RVQ codes alongside JSON cache metadata."""
    stat = ref_audio.stat()
    cache_path.write_bytes(codes_bytes)
    meta = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "codec": codec_name,
        "ref_T": ref_t,
    }
    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
