"""Pluggable CPU STT provider layer (Layer 1)."""

from __future__ import annotations

from adapters.stt.backends import (
    GigaAMBackendSpec,
    GigaAMOptions,
    TinyASRBackendSpec,
    TinyASROptions,
    default_stt_python,
    default_tinyasr_bin,
)
from adapters.stt.base import (
    AudioSourceFactory,
    SttBackendPlugin,
    SttBackendSpec,
    SttCommonConfig,
    SttWorker,
)
from adapters.stt.registry import (
    all_stt_plugins,
    available_stt_backends,
    create_stt_worker,
    get_stt_plugin,
    register_stt_backend,
    register_stt_plugin,
)
from adapters.stt.runner import SubprocessSttWorker

__all__ = [
    "AudioSourceFactory",
    "GigaAMBackendSpec",
    "GigaAMOptions",
    "SttBackendPlugin",
    "SttBackendSpec",
    "SttCommonConfig",
    "SttWorker",
    "SubprocessSttWorker",
    "TinyASRBackendSpec",
    "TinyASROptions",
    "all_stt_plugins",
    "available_stt_backends",
    "create_stt_worker",
    "default_stt_python",
    "default_tinyasr_bin",
    "get_stt_plugin",
    "register_stt_backend",
    "register_stt_plugin",
]
