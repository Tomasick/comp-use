"""Pluggable GigaAM-v4 (ONNX + Silero VAD) STT backend (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from adapters.stt.base import AudioSourceFactory, SttCommonConfig
from adapters.stt.runner import SubprocessSttWorker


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
