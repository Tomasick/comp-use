"""Configuration schema and parser for `[tts]` (Layer 1)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_TTS_BACKENDS = frozenset({"omnivoice", "supertonic", "openai_http"})
DEFAULT_LIB_REL = (
    Path("tts")
    / "omnivoice.cpp"
    / "build"
    / ("omnivoice.dll" if sys.platform == "win32" else "libomnivoice.so")
)
DEFAULT_MODEL_REL = Path("tts") / "models" / "omnivoice" / "omnivoice-base-Q4_K_M.gguf"
DEFAULT_CODEC_REL = Path("tts") / "models" / "omnivoice" / "omnivoice-tokenizer-Q4_K_M.gguf"
DEFAULT_SUPERTONIC_REL = Path("tts") / "models" / "supertonic-3"


def _resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _opt_path(raw: Any, base: Path) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return _resolve_path(text, base) if text else None


def _opt_str(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


@dataclass(frozen=True, slots=True)
class TtsConfig:
    """Settings for optional local CPU-only OmniVoice or OpenAI-compatible HTTP TTS."""

    enabled: bool = False
    backend: str = "omnivoice"
    lib_path: Path = DEFAULT_LIB_REL
    model_path: Path = DEFAULT_MODEL_REL
    codec_path: Path = DEFAULT_CODEC_REL
    supertonic_dir: Path = DEFAULT_SUPERTONIC_REL
    style_path: Path | None = None
    speed: float = 1.05
    url: str = "http://127.0.0.1:8090"
    num_step: int = 12
    language: str = "Russian"
    voice: str = ""
    instruct: str = ""
    ref_audio: Path | None = None
    ref_text: str = ""
    audio_device: str | None = None
    stream_sentences: bool = True
    normalize_numbers: bool = True
    prompt_hint: bool = True


def validate_tts_config(cfg: TtsConfig) -> TtsConfig:
    """Validate `[tts]` fields and raise `ValueError` on unsupported values."""
    if cfg.backend not in VALID_TTS_BACKENDS:
        raise ValueError(
            f"invalid [tts].backend={cfg.backend!r}; expected one of {sorted(VALID_TTS_BACKENDS)}"
        )
    if not (2 <= cfg.num_step <= 64):
        raise ValueError(f"invalid [tts].num_step={cfg.num_step!r}; expected 2..64")
    if not (0.5 <= cfg.speed <= 2.0):
        raise ValueError(f"invalid [tts].speed={cfg.speed!r}; expected 0.5..2.0")
    return cfg


def default_tts_config(base: Path) -> TtsConfig:
    """Build default `TtsConfig` anchored at repository root `base`."""
    return TtsConfig(
        lib_path=(base / DEFAULT_LIB_REL).resolve(),
        model_path=(base / DEFAULT_MODEL_REL).resolve(),
        codec_path=(base / DEFAULT_CODEC_REL).resolve(),
        supertonic_dir=(base / DEFAULT_SUPERTONIC_REL).resolve(),
    )


def parse_tts_config(table: dict[str, Any], base: Path) -> TtsConfig:
    """Parse the `[tts]` TOML table relative to `base`."""
    raw_lib = str(table.get("lib_path", "auto")).strip()
    if not raw_lib or raw_lib.lower() == "auto":
        raw_lib = str(DEFAULT_LIB_REL)
    raw_model = str(table.get("model_path", str(DEFAULT_MODEL_REL))).strip() or str(
        DEFAULT_MODEL_REL
    )
    raw_codec = str(table.get("codec_path", str(DEFAULT_CODEC_REL))).strip() or str(
        DEFAULT_CODEC_REL
    )
    raw_st_dir = str(table.get("supertonic_dir", str(DEFAULT_SUPERTONIC_REL))).strip() or str(
        DEFAULT_SUPERTONIC_REL
    )
    cfg = TtsConfig(
        enabled=bool(table.get("enabled", False)),
        backend=str(table.get("backend", "omnivoice")).strip().lower(),
        lib_path=_resolve_path(raw_lib, base),
        model_path=_resolve_path(raw_model, base),
        codec_path=_resolve_path(raw_codec, base),
        supertonic_dir=_resolve_path(raw_st_dir, base),
        style_path=_opt_path(table.get("style_path"), base),
        speed=float(table.get("speed", 1.05)),
        url=str(table.get("url", "http://127.0.0.1:8090")).strip().rstrip("/"),
        num_step=int(table.get("num_step", 12)),
        language=str(table.get("language", "Russian")).strip(),
        voice=str(table.get("voice", "")).strip(),
        instruct=str(table.get("instruct", "")).strip(),
        ref_audio=_opt_path(table.get("ref_audio"), base),
        ref_text=str(table.get("ref_text", "")).strip(),
        audio_device=_opt_str(table.get("audio_device")),
        stream_sentences=bool(table.get("stream_sentences", True)),
        normalize_numbers=bool(table.get("normalize_numbers", True)),
        prompt_hint=bool(table.get("prompt_hint", True)),
    )
    return validate_tts_config(cfg)


def format_tts_config(cfg: TtsConfig) -> str:
    """Format `[tts]` settings for `--show-config`."""
    ref = str(cfg.ref_audio) if cfg.ref_audio is not None else "<auto>"
    dev = cfg.audio_device or "<default>"
    return (
        f"  [tts]     enabled={cfg.enabled} backend={cfg.backend} "
        f"num_step={cfg.num_step} lang={cfg.language} ref_audio={ref} "
        f"device={dev} stream={cfg.stream_sentences} "
        f"normalize={cfg.normalize_numbers} prompt_hint={cfg.prompt_hint}"
    )
