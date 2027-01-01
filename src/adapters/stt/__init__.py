"""Pluggable CPU STT provider layer (Layer 1)."""

from __future__ import annotations

from adapters.stt.backends import (
    GigaAMBackendSpec,
    GigaAMOptions,
    TinyASRBackendSpec,
    TinyASROptions,
)
from adapters.stt.base import AudioSourceFactory, SttBackendSpec, SttCommonConfig, SttWorker
from adapters.stt.registry import (
    available_stt_backends,
    create_stt_worker,
    register_stt_backend,
)
from adapters.stt.runner import SubprocessSttWorker

__all__ = [
    "AudioSourceFactory",
    "GigaAMBackendSpec",
    "GigaAMOptions",
    "SttBackendSpec",
    "SttCommonConfig",
    "SttWorker",
    "SubprocessSttWorker",
    "TinyASRBackendSpec",
    "TinyASROptions",
    "available_stt_backends",
    "create_stt_worker",
    "register_stt_backend",
]
