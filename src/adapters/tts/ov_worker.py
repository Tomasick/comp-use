"""Standalone CPU-only `libomnivoice.so` NDJSON subprocess worker (Layer 1)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import base64
import ctypes
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from adapters.tts.ov_ffi import (
    MAX_REF_WARN_S,
    OV_CANCEL_CB,
    OV_CHUNK_CB,
    OV_STATUS_CANCELLED,
    OV_STATUS_OK,
    OvAudio,
    OvInitParams,
    OvTtsParams,
    OvVoiceRef,
    float_to_s16le,
    load_omnivoice_lib,
    read_ovref_cache,
    read_wav_mono_24k,
    write_ovref_cache,
)


def _read_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return 0.0
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        return 0.0
    return 0.0


def _emit(payload: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with lock:
        sys.stdout.write(line)
        sys.stdout.flush()


class _WorkerState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.cmd_cv = threading.Condition()
        self.pending: list[dict[str, Any]] = []
        self.cancel_id = -1
        self.stop = False
        self.lib = load_omnivoice_lib(args.lib)
        self.ctx: int | None = None
        self.ref_codes_buf: ctypes.Array[ctypes.c_int32] | None = None
        self.ref_t = 0
        self.ref_text_b: bytes = b""

    def init_context(self) -> str:
        iparams = OvInitParams()
        self.lib.ov_init_default_params(ctypes.byref(iparams))
        iparams.model_path = str(self.args.model).encode("utf-8")
        iparams.codec_path = str(self.args.codec).encode("utf-8")
        iparams.device = b"CPU"
        iparams.use_fa = False
        ctx = self.lib.ov_init(ctypes.byref(iparams))
        if not ctx:
            err = (self.lib.ov_last_error() or b"unknown error").decode("utf-8", "replace")
            raise RuntimeError(f"ov_init failed: {err}")
        self.ctx = ctx
        if self.args.ref_audio is not None and self.args.ref_text:
            self._load_voice_ref(self.args.ref_audio, self.args.ref_text)
        return (self.lib.ov_version() or b"").decode("utf-8", "replace")

    def _load_voice_ref(self, ref_audio: Path, ref_text: str) -> None:
        cache_path = ref_audio.with_suffix(".ovref")
        codec_name = self.args.codec.name
        cached = read_ovref_cache(cache_path, ref_audio, codec_name)
        if cached is not None:
            raw_bytes, ref_t = cached
        else:
            raw_bytes, ref_t = self._extract_and_cache(ref_audio, cache_path, codec_name)
        n_ints = len(raw_bytes) // ctypes.sizeof(ctypes.c_int32)
        buf = (ctypes.c_int32 * n_ints).from_buffer_copy(raw_bytes)
        self.ref_codes_buf = buf
        self.ref_t = ref_t
        self.ref_text_b = ref_text.encode("utf-8")

    def _extract_and_cache(
        self, ref_audio: Path, cache_path: Path, codec_name: str
    ) -> tuple[bytes, int]:
        samples, duration_s = read_wav_mono_24k(ref_audio)
        if duration_s > MAX_REF_WARN_S:
            print(
                f"[tts-worker] warning: ref_audio is {duration_s:.1f}s (>10s slows synthesis)",
                file=sys.stderr,
            )
        pcm_buf = (ctypes.c_float * len(samples))(*samples)
        vref = OvVoiceRef()
        rc = self.lib.ov_extract_voice_ref(self.ctx, pcm_buf, len(samples), ctypes.byref(vref))
        if rc != OV_STATUS_OK:
            err = (self.lib.ov_last_error() or b"extract failed").decode("utf-8", "replace")
            raise RuntimeError(f"ov_extract_voice_ref failed: {err}")
        try:
            n_bytes = vref.num_codebooks * vref.ref_T * ctypes.sizeof(ctypes.c_int32)
            raw = ctypes.string_at(vref.ref_codes, n_bytes)
            write_ovref_cache(cache_path, ref_audio, codec_name, raw, vref.ref_T)
            return raw, int(vref.ref_T)
        finally:
            self.lib.ov_voice_ref_free(ctypes.byref(vref))

    def _is_cancelled(self, req_id: int) -> bool:
        return self.stop or req_id <= self.cancel_id

    def _emit_synth_result(self, req_id: int, rc: int, elapsed_ms: float) -> None:
        if rc == OV_STATUS_CANCELLED or self._is_cancelled(req_id):
            payload: dict[str, Any] = {
                "event": "done",
                "id": req_id,
                "synth_ms": elapsed_ms,
                "cancelled": True,
            }
            _emit(payload, self.lock)
            return
        if rc != OV_STATUS_OK:
            err = (self.lib.ov_last_error() or b"synth failed").decode("utf-8", "replace")
            _emit({"event": "error", "id": req_id, "message": err}, self.lock)
            return
        payload = {
            "event": "done",
            "id": req_id,
            "synth_ms": elapsed_ms,
            "rss_mb": _read_rss_mb(),
        }
        _emit(payload, self.lock)

    def handle_synth(self, msg: dict[str, Any]) -> None:
        req_id = int(msg["id"])
        text_b = str(msg.get("text", "")).encode("utf-8")
        lang_b = str(msg.get("lang", self.args.lang)).encode("utf-8")
        steps = int(msg.get("steps", self.args.steps))
        if not text_b or self._is_cancelled(req_id):
            _emit({"event": "done", "id": req_id, "synth_ms": 0.0, "cancelled": True}, self.lock)
            return
        t0 = time.perf_counter()

        def _on_cancel(_ud: int | None) -> bool:
            return self._is_cancelled(req_id)

        def _on_chunk(ptr: Any, n_samples: int, _ud: int | None) -> bool:
            if self._is_cancelled(req_id):
                return False
            if n_samples > 0:
                pcm = float_to_s16le([ptr[i] for i in range(n_samples)])
                _emit(
                    {"event": "pcm", "id": req_id, "b64": base64.b64encode(pcm).decode("ascii")},
                    self.lock,
                )
            return True

        params = OvTtsParams()
        self.lib.ov_tts_default_params(ctypes.byref(params))
        params.text = text_b
        params.lang = lang_b if lang_b else None
        params.instruct = self.args.instruct.encode("utf-8") if self.args.instruct else None
        params.mg_num_step = steps
        params.cancel = OV_CANCEL_CB(_on_cancel)
        params.on_chunk = OV_CHUNK_CB(_on_chunk)
        if self.ref_codes_buf is not None and self.ref_t > 0:
            params.ref_audio_tokens = ctypes.cast(
                self.ref_codes_buf, ctypes.POINTER(ctypes.c_int32)
            )
            params.ref_T = self.ref_t
            params.ref_text = self.ref_text_b
        audio = OvAudio()
        rc = self.lib.ov_synthesize(self.ctx, ctypes.byref(params), ctypes.byref(audio))
        self.lib.ov_audio_free(ctypes.byref(audio))
        self._emit_synth_result(req_id, rc, round((time.perf_counter() - t0) * 1000.0, 1))

    def close(self) -> None:
        if self.ctx:
            self.lib.ov_free(self.ctx)
            self.ctx = None


def _dispatch_cmd(state: _WorkerState, msg: dict[str, Any]) -> bool:
    cmd = msg.get("cmd")
    with state.cmd_cv:
        if cmd == "quit":
            state.stop = True
            state.cmd_cv.notify_all()
            return False
        if cmd == "cancel":
            state.cancel_id = max(state.cancel_id, int(msg.get("id", 0)))
            state.pending.clear()
            state.cmd_cv.notify_all()
        elif cmd == "synth":
            state.pending.append(msg)
            state.cmd_cv.notify_all()
    return True


def _reader_loop(state: _WorkerState) -> None:
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not _dispatch_cmd(state, msg):
                return
    except (OSError, ValueError):
        pass
    with state.cmd_cv:
        state.stop = True
        state.cmd_cv.notify_all()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only libomnivoice NDJSON worker")
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--lang", default="Russian")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--instruct", default="")
    parser.add_argument("--ref-audio", type=Path, default=None)
    parser.add_argument("--ref-text", default="")
    return parser.parse_args()


def main() -> int:
    state = _WorkerState(_parse_args())
    try:
        version = state.init_context()
        _emit({"event": "ready", "version": version, "rss_mb": _read_rss_mb()}, state.lock)
    except Exception as exc:
        _emit({"event": "error", "id": 0, "message": str(exc)}, state.lock)
        state.close()
        return 1
    threading.Thread(target=_reader_loop, args=(state,), daemon=True).start()
    try:
        while True:
            with state.cmd_cv:
                while not state.pending and not state.stop:
                    state.cmd_cv.wait()
                if state.stop:
                    break
                msg = state.pending.pop(0)
            state.handle_synth(msg)
    except KeyboardInterrupt:
        return 0
    finally:
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
