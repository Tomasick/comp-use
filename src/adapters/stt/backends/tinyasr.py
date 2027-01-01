"""Pluggable TinyASR (Zipformer + tinylid + neural EOU) STT backend (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from adapters.stt.base import AudioSourceFactory, SttCommonConfig
from adapters.stt.runner import SubprocessSttWorker


@dataclass(frozen=True, slots=True)
class TinyASROptions:
    """Backend-specific options for the native Rust `tinyasr-worker` binary."""

    worker_bin: Path
    model_dir: Path
    lang: str = "auto"
    langs: tuple[str, ...] = ("ru", "en")
    lid_model: Path | None = None
    lid_window_ms: int = 640
    lid_min_prob: float = 0.55
    threads: int = 4
    beam: int = 4
    low_cpu: bool = False
    eou: bool = True
    eou_max_silence_ms: int = 1500
    hotwords: tuple[str, ...] = ()
    context_score: float = 0.0


class TinyASRBackendSpec:
    """Builds CLI arguments and validates files for `native/tinyasr-worker`."""

    name = "tinyasr"

    def __init__(self, options: TinyASROptions) -> None:
        self.options = options

    def validate_paths(self) -> None:
        opt = self.options
        if not opt.worker_bin.exists():
            raise FileNotFoundError(f"TinyASR worker binary not found: {opt.worker_bin}")
        if not opt.model_dir.exists():
            raise FileNotFoundError(f"TinyASR model dir not found: {opt.model_dir}")
        if opt.lid_model is not None and not opt.lid_model.exists():
            raise FileNotFoundError(f"TinyLID model file not found: {opt.lid_model}")

    def build_command(self, common: SttCommonConfig) -> list[str]:
        opt = self.options
        cmd = [str(opt.worker_bin), "--model-dir", str(opt.model_dir), "--lang", opt.lang]
        if opt.langs:
            cmd.extend(["--langs", ",".join(opt.langs)])
        if opt.lid_model is not None:
            cmd.extend(["--lid-model", str(opt.lid_model)])
        flags = (
            ("--lid-window-ms", opt.lid_window_ms),
            ("--lid-min-prob", opt.lid_min_prob),
            ("--threads", opt.threads),
            ("--beam", opt.beam),
            ("--eou-max-silence-ms", opt.eou_max_silence_ms),
            ("--vad-threshold", common.vad_threshold),
            ("--onset-ms", common.onset_ms),
            ("--silence-ms", common.silence_ms),
            ("--preroll-ms", common.preroll_ms),
            ("--chunk-ms", common.chunk_ms),
        )
        cmd.extend(str(x) for pair in flags for x in pair)
        if opt.low_cpu:
            cmd.append("--low-cpu")
        if not opt.eou:
            cmd.append("--no-eou")
        for phrase in opt.hotwords:
            cmd.extend(["--hotword", phrase])
        if opt.context_score > 0.0:
            cmd.extend(["--context-score", str(opt.context_score)])
        return cmd

    def extra_env(self) -> dict[str, str]:
        return {}


def build_tinyasr_worker(
    common: SttCommonConfig,
    options: TinyASROptions,
    audio_source_factory: AudioSourceFactory | None = None,
) -> SubprocessSttWorker:
    """Create a `SubprocessSttWorker` configured for TinyASR."""
    return SubprocessSttWorker(
        TinyASRBackendSpec(options),
        common,
        audio_source_factory=audio_source_factory,
    )
