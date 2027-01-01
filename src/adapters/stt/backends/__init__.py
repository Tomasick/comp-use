"""Built-in pluggable STT backend registrations (Layer 1)."""

from __future__ import annotations

from adapters.stt.backends.gigaam import GigaAMBackendSpec, GigaAMOptions, build_gigaam_worker
from adapters.stt.backends.tinyasr import (
    TinyASRBackendSpec,
    TinyASROptions,
    build_tinyasr_worker,
)
from adapters.stt.registry import register_stt_backend

register_stt_backend("gigaam", build_gigaam_worker)
register_stt_backend("tinyasr", build_tinyasr_worker)

__all__ = [
    "GigaAMBackendSpec",
    "GigaAMOptions",
    "TinyASRBackendSpec",
    "TinyASROptions",
    "build_gigaam_worker",
    "build_tinyasr_worker",
]
