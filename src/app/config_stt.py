"""STT subsection parsers (`[stt]`, `[stt.gigaam]`, `[stt.tinyasr]`) (Layer 3)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from adapters.stt import GigaAMOptions, TinyASROptions


def default_tinyasr_bin(base: Path, *, platform: str | None = None) -> Path:
    """Return the default native TinyASR worker binary path for the target OS."""
    plat = platform if platform is not None else sys.platform
    exe = "tinyasr-worker.exe" if plat == "win32" else "tinyasr-worker"
    return base / "native" / "target" / "release" / exe


def default_stt_python(base: Path, *, platform: str | None = None) -> Path:
    """Return the default CPU STT venv Python path for the target OS."""
    plat = platform if platform is not None else sys.platform
    rel = "stt/.venv/Scripts/python.exe" if plat == "win32" else "stt/.venv/bin/python"
    return base / rel


def _resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else base / path


def _opt_str(val: Any) -> str | None:
    text = str(val).strip() if val is not None else ""
    return text or None


def _parse_str_tuple(val: Any, field_name: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, list):
        raise ValueError(f"config option {field_name} must be a list of strings")
    return tuple(s for item in val if (s := str(item).strip()))


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    val = data.get(name, {})
    if not isinstance(val, dict):
        raise ValueError(f"config section [{name}] must be a table")
    return val


def parse_gigaam(stt: dict[str, Any], base: Path) -> GigaAMOptions:
    """Parse `[stt.gigaam]` with backward-compatible fallback to flat `[stt]` keys."""
    ga = _section(stt, "gigaam")
    raw_py = str(ga.get("python", stt.get("python", "auto"))).strip()
    py_bin = (
        default_stt_python(base)
        if not raw_py or raw_py.lower() == "auto"
        else _resolve_path(raw_py, base)
    )
    script = str(ga.get("script", stt.get("script", "stt/worker.py")))
    model_dir = str(ga.get("model_dir", stt.get("model_dir", "stt/models/gigaam-v4-320ms")))
    return GigaAMOptions(
        python_bin=py_bin,
        script_path=_resolve_path(script, base),
        model_dir=_resolve_path(model_dir, base),
        future_ms=int(ga.get("future_ms", stt.get("future_ms", 320))),
    )


def parse_tinyasr(stt: dict[str, Any], backend: str, base: Path) -> TinyASROptions:
    """Parse `[stt.tinyasr]` with backward-compatible fallback to flat `[stt]` keys."""
    ta = _section(stt, "tinyasr")
    raw_bin = str(ta.get("bin", stt.get("bin", "auto"))).strip()
    worker_bin = (
        default_tinyasr_bin(base)
        if not raw_bin or raw_bin.lower() == "auto"
        else _resolve_path(raw_bin, base)
    )
    raw_model = ta.get("model_dir")
    if raw_model is None and backend == "tinyasr" and "model_dir" in stt:
        raw_model = stt["model_dir"]
    model_dir = _resolve_path(str(raw_model or "stt/models/tinyasr"), base)
    raw_lid = _opt_str(ta.get("lid_model"))
    raw_langs = _parse_str_tuple(ta.get("langs"), "[stt.tinyasr].langs")
    return TinyASROptions(
        worker_bin=worker_bin,
        model_dir=model_dir,
        lang=str(ta.get("lang", stt.get("lang", "auto"))).strip().lower() or "auto",
        langs=tuple(s.lower() for s in raw_langs) or ("ru", "en"),
        lid_model=_resolve_path(raw_lid, base) if raw_lid is not None else None,
        lid_window_ms=int(ta.get("lid_window_ms", 640)),
        lid_min_prob=float(ta.get("lid_min_prob", 0.55)),
        threads=int(ta.get("threads", 4)),
        beam=int(ta.get("beam", 4)),
        low_cpu=bool(ta.get("low_cpu", False)),
        eou=bool(ta.get("eou", True)),
        eou_max_silence_ms=int(ta.get("eou_max_silence_ms", 1500)),
        hotwords=_parse_str_tuple(ta.get("hotwords"), "[stt.tinyasr].hotwords"),
        context_score=float(ta.get("context_score", 0.0)),
    )
