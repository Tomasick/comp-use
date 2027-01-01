"""Pluggable GigaAM-v4 (ONNX + Silero VAD) STT backend plugin (Layer 1)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapters.stt.base import (
    AudioSourceFactory,
    SttBackendPlugin,
    SttCommonConfig,
    resolve_path,
)
from adapters.stt.runner import SubprocessSttWorker


def default_stt_python(base: Path, *, platform: str | None = None) -> Path:
    """Return the default CPU STT venv Python path for the target OS."""
    plat = platform if platform is not None else sys.platform
    rel = "stt/.venv/Scripts/python.exe" if plat == "win32" else "stt/.venv/bin/python"
    return base / rel


@dataclass(frozen=True, slots=True)
class GigaAMOptions:
    """Backend-specific options for the CPU Python GigaAM-v4 worker."""

    python_bin: Path
    script_path: Path
    model_dir: Path
    future_ms: int = 320


class GigaAMBackendSpec:
    """Builds CLI arguments and validates files for `stt/worker.py`."""

    name = "gigaam"

    def __init__(self, options: GigaAMOptions) -> None:
        self.options = options

    def validate_paths(self) -> None:
        opt = self.options
        for label, path in (
            ("STT python", opt.python_bin),
            ("STT script", opt.script_path),
            ("STT model dir", opt.model_dir),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")

    def build_command(self, common: SttCommonConfig) -> list[str]:
        opt = self.options
        flags = (
            ("--model-dir", opt.model_dir),
            ("--future-ms", opt.future_ms),
            ("--vad-threshold", common.vad_threshold),
            ("--onset-ms", common.onset_ms),
            ("--silence-ms", common.silence_ms),
            ("--preroll-ms", common.preroll_ms),
            ("--chunk-ms", common.chunk_ms),
        )
        return [
            str(opt.python_bin),
            str(opt.script_path),
            *(str(x) for pair in flags for x in pair),
        ]

    def extra_env(self) -> dict[str, str]:
        return {}


def build_gigaam_worker(
    common: SttCommonConfig,
    options: GigaAMOptions,
    audio_source_factory: AudioSourceFactory | None = None,
) -> SubprocessSttWorker:
    """Create a `SubprocessSttWorker` configured for GigaAM-v4."""
    return SubprocessSttWorker(
        GigaAMBackendSpec(options),
        common,
        audio_source_factory=audio_source_factory,
    )


def default_gigaam_options(base: Path) -> GigaAMOptions:
    """Build default `GigaAMOptions` anchored at `base`."""
    return GigaAMOptions(
        python_bin=default_stt_python(base),
        script_path=base / "stt" / "worker.py",
        model_dir=base / "stt" / "models" / "gigaam-v4-320ms",
    )


def parse_gigaam_config(
    table: dict[str, Any], stt_root: dict[str, Any], base: Path
) -> GigaAMOptions:
    """Parse `[stt.gigaam]` with backward-compatible fallback to flat `[stt]` keys."""
    raw_py = str(table.get("python", stt_root.get("python", "auto"))).strip()
    py_bin = (
        default_stt_python(base)
        if not raw_py or raw_py.lower() == "auto"
        else resolve_path(raw_py, base)
    )
    script = str(table.get("script", stt_root.get("script", "stt/worker.py")))
    model_dir = str(table.get("model_dir", stt_root.get("model_dir", "stt/models/gigaam-v4-320ms")))
    return GigaAMOptions(
        python_bin=py_bin,
        script_path=resolve_path(script, base),
        model_dir=resolve_path(model_dir, base),
        future_ms=int(table.get("future_ms", stt_root.get("future_ms", 320))),
    )


def format_gigaam_config(opts: GigaAMOptions) -> str:
    """Format `[stt.gigaam]` settings for `--show-config`."""
    return (
        f"  [stt.gigaam] python={opts.python_bin} script={opts.script_path} "
        f"model_dir={opts.model_dir} future_ms={opts.future_ms}"
    )


def register_gigaam_cli_args(parser: argparse.ArgumentParser, opts: GigaAMOptions) -> None:
    """Register GigaAM-specific CLI flags."""
    parser.add_argument("--stt-python", type=Path, default=opts.python_bin)
    parser.add_argument("--stt-script", type=Path, default=opts.script_path)
    parser.add_argument("--stt-model-dir", type=Path, default=opts.model_dir)
    parser.add_argument("--future-ms", type=int, default=opts.future_ms)


def gigaam_options_from_cli(_base_opts: GigaAMOptions, args: argparse.Namespace) -> GigaAMOptions:
    """Build `GigaAMOptions` from parsed CLI arguments."""
    return GigaAMOptions(
        python_bin=args.stt_python,
        script_path=args.stt_script,
        model_dir=args.stt_model_dir,
        future_ms=args.future_ms,
    )


GIGAAM_PLUGIN = SttBackendPlugin(
    name="gigaam",
    factory=build_gigaam_worker,
    default_options=default_gigaam_options,
    parse_config=parse_gigaam_config,
    format_config=format_gigaam_config,
    register_cli_args=register_gigaam_cli_args,
    options_from_cli=gigaam_options_from_cli,
)
