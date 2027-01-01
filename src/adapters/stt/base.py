"""Shared contracts and configuration types for pluggable STT backends (Layer 1)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from adapters.audio import AudioSource
from adapters.stt_router import STTRouter

AudioSourceFactory = Callable[[Path | None, str | None], AudioSource]


@dataclass(frozen=True, slots=True)
class SttCommonConfig:
    """Backend-agnostic streaming VAD and audio capture settings."""

    vad_threshold: float = 0.5
    silence_ms: int = 480
    onset_ms: int = 96
    preroll_ms: int = 192
    chunk_ms: int = 96
    audio_path: Path | None = None
    source: str | None = None
    startup_timeout_s: float = 30.0


class SttWorker(Protocol):
    """Runtime contract implemented by every pluggable STT backend."""

    @property
    def backend_name(self) -> str: ...

    def run(self, router: STTRouter, on_ready: Callable[[], None] | None = None) -> None: ...

    def stop(self) -> None: ...


class SttBackendSpec(Protocol):
    """Subprocess NDJSON backend specification plugged into `SubprocessSttWorker`."""

    @property
    def name(self) -> str: ...

    def validate_paths(self) -> None: ...

    def build_command(self, common: SttCommonConfig) -> list[str]: ...

    def extra_env(self) -> dict[str, str]: ...
