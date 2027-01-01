"""Built-in pluggable STT backend registrations (Layer 1)."""

from __future__ import annotations

from adapters.stt.backends.gigaam import (
    GIGAAM_PLUGIN,
    GigaAMBackendSpec,
    GigaAMOptions,
    build_gigaam_worker,
    default_stt_python,
)
from adapters.stt.backends.tinyasr import (
    TINYASR_PLUGIN,
    TinyASRBackendSpec,
    TinyASROptions,
    build_tinyasr_worker,
    default_tinyasr_bin,
)
from adapters.stt.registry import register_stt_plugin

register_stt_plugin(GIGAAM_PLUGIN)
register_stt_plugin(TINYASR_PLUGIN)

__all__ = [
    "GIGAAM_PLUGIN",
    "TINYASR_PLUGIN",
    "GigaAMBackendSpec",
    "GigaAMOptions",
    "TinyASRBackendSpec",
    "TinyASROptions",
    "build_gigaam_worker",
    "build_tinyasr_worker",
    "default_stt_python",
    "default_tinyasr_bin",
]
