"""Plugin registry mapping backend names to STT worker factories (Layer 1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from adapters.stt.base import AudioSourceFactory, SttCommonConfig, SttWorker

SttWorkerFactory = Callable[[SttCommonConfig, Any, AudioSourceFactory | None], SttWorker]

_REGISTRY: dict[str, SttWorkerFactory] = {}


def register_stt_backend(name: str, factory: SttWorkerFactory) -> None:
    """Register a pluggable STT backend factory under a normalized lowercase name."""
    norm = name.strip().lower()
    if not norm:
        raise ValueError("STT backend name must be non-empty")
    _REGISTRY[norm] = factory


def available_stt_backends() -> tuple[str, ...]:
    """Return all registered STT backend identifiers in sorted order."""
    return tuple(sorted(_REGISTRY))


def create_stt_worker(
    backend: str,
    common: SttCommonConfig,
    options: Any,
    *,
    audio_source_factory: AudioSourceFactory | None = None,
) -> SttWorker:
    """Instantiate a registered STT worker backend by name."""
    norm = backend.strip().lower()
    factory = _REGISTRY.get(norm)
    if factory is None:
        known = ", ".join(available_stt_backends()) or "<none>"
        raise ValueError(f"unknown STT backend {backend!r}; available: {known}")
    return factory(common, options, audio_source_factory)
