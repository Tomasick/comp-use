"""CPU-only ONNX Runtime client for Supertonic 3 multilingual TTS (0 MB VRAM, Layer 1)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unicodedata import normalize

from adapters.tts.config import TtsConfig
from adapters.tts.ov_ffi import prepare_pcm_s16le

_EMOJI_RE = re.compile(
    "[\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f\U0001f780-\U0001f7ff\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff\U0001fa00-\U0001fa6f\U0001fa70-\U0001faff"
    "\u2600-\u26ff\u2700-\u27bf\U0001f1e6-\U0001f1ff]+",
    flags=re.UNICODE,
)
_CHAR_MAP = {
    "–": "-",
    "‑": "-",
    "—": "-",
    "_": " ",
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "´": "'",
    "`": "'",
    "[": " ",
    "]": " ",
    "|": " ",
    "/": " ",
    "#": " ",
    "→": " ",
    "←": " ",
}
_LANG_MAP = {"russian": "ru", "ru": "ru", "english": "en", "en": "en"}


def _resolve_lang(raw: str) -> str:
    low = raw.strip().lower()
    if low in _LANG_MAP:
        return _LANG_MAP[low]
    return low[:2] if len(low) >= 2 else "ru"


def preprocess_supertonic_text(text: str, lang: str) -> str:
    """Normalize text for Supertonic 3 `unicode_indexer.json` lookup."""
    cleaned = _EMOJI_RE.sub("", normalize("NFKD", text))
    for src, dst in _CHAR_MAP.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"[♥☆♡©\\]", "", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:'])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", cleaned):
        cleaned += "."
    code = _resolve_lang(lang)
    return f"<{code}>{cleaned}</{code}>"


def resolve_style_path(cfg: TtsConfig) -> Path:
    """Return the configured custom `.json` voice style path or preset fallback."""
    if cfg.style_path is not None:
        return cfg.style_path
    name = cfg.voice or "F1"
    return cfg.supertonic_dir / "voice_styles" / f"{name}.json"


class SupertonicClient:
    """Runs Supertonic 3 ONNX models strictly on CPU with pluggable `.json` voice styles."""

    def __init__(self, cfg: TtsConfig) -> None:
        self._cfg = cfg
        self._sample_rate = 44100
        self._base_chunk_size = 512
        self._chunk_compress = 6
        self._latent_dim = 24
        self._indexer: list[int] = []
        self._dp: Any = None
        self._text_enc: Any = None
        self._vec_est: Any = None
        self._vocoder: Any = None
        self._style_ttl: Any = None
        self._style_dp: Any = None
        self._cancel = threading.Event()

    @property
    def sample_rate(self) -> int:
        """Native output sample rate reported by Supertonic `tts.json`."""
        return self._sample_rate

    def _load_sync(self) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import numpy as np
        import onnxruntime as ort

        onnx_dir = self._cfg.supertonic_dir / "onnx"
        cfgs = json.loads((onnx_dir / "tts.json").read_text(encoding="utf-8"))
        self._sample_rate = int(cfgs["ae"]["sample_rate"])
        self._base_chunk_size = int(cfgs["ae"]["base_chunk_size"])
        self._chunk_compress = int(cfgs["ttl"]["chunk_compress_factor"])
        self._latent_dim = int(cfgs["ttl"]["latent_dim"])
        self._indexer = json.loads((onnx_dir / "unicode_indexer.json").read_text(encoding="utf-8"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self._dp = ort.InferenceSession(
            str(onnx_dir / "duration_predictor.onnx"), opts, providers=providers
        )
        self._text_enc = ort.InferenceSession(
            str(onnx_dir / "text_encoder.onnx"), opts, providers=providers
        )
        self._vec_est = ort.InferenceSession(
            str(onnx_dir / "vector_estimator.onnx"), opts, providers=providers
        )
        self._vocoder = ort.InferenceSession(
            str(onnx_dir / "vocoder.onnx"), opts, providers=providers
        )

        style_file = resolve_style_path(self._cfg)
        style_data = json.loads(style_file.read_text(encoding="utf-8"))
        ttl = np.array(style_data["style_ttl"]["data"], dtype=np.float32)
        dp = np.array(style_data["style_dp"]["data"], dtype=np.float32)
        self._style_ttl = ttl.reshape(tuple(style_data["style_ttl"]["dims"]))
        self._style_dp = dp.reshape(tuple(style_data["style_dp"]["dims"]))

    async def start(self) -> None:
        if self._vocoder is not None:
            return
        await asyncio.to_thread(self._load_sync)

    def _encode_text(self, text: str) -> tuple[Any, Any]:
        import numpy as np

        proc = preprocess_supertonic_text(text, self._cfg.language)
        ids = [
            self._indexer[ord(ch)]
            if ord(ch) < len(self._indexer) and self._indexer[ord(ch)] >= 0
            else 0
            for ch in proc
        ]
        text_ids = np.array([ids], dtype=np.int64)
        text_mask = np.ones((1, 1, len(ids)), dtype=np.float32)
        return text_ids, text_mask

    def _synth_sync(self, text: str) -> bytes:
        import numpy as np

        self._cancel.clear()
        text_ids, text_mask = self._encode_text(text)
        dur = self._dp.run(
            None, {"text_ids": text_ids, "style_dp": self._style_dp, "text_mask": text_mask}
        )[0]
        dur = dur / max(0.5, float(self._cfg.speed))
        text_emb = self._text_enc.run(
            None, {"text_ids": text_ids, "style_ttl": self._style_ttl, "text_mask": text_mask}
        )[0]

        chunk_size = self._base_chunk_size * self._chunk_compress
        wav_len_max = float(dur.max()) * self._sample_rate
        latent_len = max(1, int((wav_len_max + chunk_size - 1) // chunk_size))
        wav_len = int(float(dur.max()) * self._sample_rate)
        latent_ids = np.arange(latent_len, dtype=np.int64)[None, :]
        latent_mask = (latent_ids < max(1, (wav_len + chunk_size - 1) // chunk_size)).astype(
            np.float32
        )[:, None, :]
        xt = np.random.randn(1, self._latent_dim * self._chunk_compress, latent_len).astype(
            np.float32
        )
        xt = xt * latent_mask

        total_step = max(2, int(self._cfg.num_step))
        total_step_np = np.array([total_step], dtype=np.float32)
        for step in range(total_step):
            if self._cancel.is_set():
                return b""
            cur = np.array([step], dtype=np.float32)
            xt = self._vec_est.run(
                None,
                {
                    "noisy_latent": xt,
                    "text_emb": text_emb,
                    "style_ttl": self._style_ttl,
                    "text_mask": text_mask,
                    "latent_mask": latent_mask,
                    "current_step": cur,
                    "total_step": total_step_np,
                },
            )[0]
        if self._cancel.is_set():
            return b""
        wav = self._vocoder.run(None, {"latent": xt})[0].reshape(-1)
        return prepare_pcm_s16le(wav.tolist(), sample_rate=self._sample_rate)

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        if self._vocoder is None:
            await self.start()
        pcm = await asyncio.to_thread(self._synth_sync, text)
        if pcm:
            yield pcm

    def cancel_active(self) -> None:
        self._cancel.set()

    async def close(self) -> None:
        self.cancel_active()
        self._dp = None
        self._text_enc = None
        self._vec_est = None
        self._vocoder = None
