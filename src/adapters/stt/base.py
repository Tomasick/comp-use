"""Shared contracts, TOML helpers, and plugin descriptor for STT backends (Layer 1)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from adapters.audio import AudioSource
from adapters.stt_router import STTRouter

AudioSourceFactory = Callable[[Path | None, str | None], AudioSource]


@dataclass(frozen=True, slots=True)
class SttCommonConfig:
    """Backend-agnostic streaming VAD and audio capture settings."""

    vad_threshold: float = 0.5
    silence_ms: int = 320
    onset_ms: int = 64
    preroll_ms: int = 192
    chunk_ms: int = 64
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


SttWorkerFactory = Callable[[SttCommonConfig, Any, AudioSourceFactory | None], SttWorker]


@dataclass(frozen=True, slots=True)
class SttBackendPlugin:
    """Self-contained STT plugin descriptor (config, formatting, CLI flags, factory)."""

    name: str
    factory: SttWorkerFactory
    default_options: Callable[[Path], Any]
    parse_config: Callable[[dict[str, Any], dict[str, Any], Path], Any]
    format_config: Callable[[Any], str]
    register_cli_args: Callable[[argparse.ArgumentParser, Any], None]
    options_from_cli: Callable[[Any, argparse.Namespace], Any]


def resolve_path(raw: str, base: Path) -> Path:
    """Resolve `raw` against `base` when relative."""
    path = Path(raw)
    return path if path.is_absolute() else base / path


def opt_str(val: Any) -> str | None:
    """Return a stripped non-empty string, or `None`."""
    text = str(val).strip() if val is not None else ""
    return text or None


def parse_str_tuple(val: Any, field_name: str) -> tuple[str, ...]:
    """Validate and parse a TOML string array into a tuple."""
    if val is None:
        return ()
    if not isinstance(val, list):
        raise ValueError(f"config option {field_name} must be a list of strings")
    return tuple(s for item in val if (s := str(item).strip()))
