"""Plugin registry mapping backend names to STT descriptors and factories (Layer 1)."""

from __future__ import annotations

import argparse
from typing import Any

from adapters.stt.base import (
    AudioSourceFactory,
    SttBackendPlugin,
    SttCommonConfig,
    SttWorker,
    SttWorkerFactory,
)

_PLUGINS: dict[str, SttBackendPlugin] = {}


def _noop_cli(_parser: argparse.ArgumentParser, _opts: Any) -> None:
    return None


def register_stt_plugin(plugin: SttBackendPlugin) -> None:
    """Register a full pluggable STT descriptor under its normalized lowercase name."""
    norm = plugin.name.strip().lower()
    if not norm:
        raise ValueError("STT backend name must be non-empty")
    _PLUGINS[norm] = plugin


def register_stt_backend(name: str, factory: SttWorkerFactory) -> None:
    """Register a minimal factory-only STT backend (no custom config or CLI flags)."""
    norm = name.strip().lower()
    if not norm:
        raise ValueError("STT backend name must be non-empty")
    register_stt_plugin(
        SttBackendPlugin(
            name=norm,
            factory=factory,
            default_options=lambda _base: None,
            parse_config=lambda _tbl, _root, _base: None,
            format_config=lambda _opts: f"  [stt.{norm}] (no backend-specific options)",
            register_cli_args=_noop_cli,
            options_from_cli=lambda base_opts, _args: base_opts,
        )
    )


def get_stt_plugin(name: str) -> SttBackendPlugin:
    """Look up a registered STT plugin by name."""
    norm = name.strip().lower()
    plugin = _PLUGINS.get(norm)
    if plugin is None:
        known = ", ".join(available_stt_backends()) or "<none>"
        raise ValueError(f"unknown STT backend {name!r}; available: {known}")
    return plugin


def all_stt_plugins() -> tuple[SttBackendPlugin, ...]:
    """Return all registered STT plugins ordered by name."""
    return tuple(_PLUGINS[k] for k in sorted(_PLUGINS))


def available_stt_backends() -> tuple[str, ...]:
    """Return all registered STT backend identifiers in sorted order."""
    return tuple(sorted(_PLUGINS))


def create_stt_worker(
    backend: str,
    common: SttCommonConfig,
    options: Any,
    *,
    audio_source_factory: AudioSourceFactory | None = None,
) -> SttWorker:
    """Instantiate a registered STT worker backend by name."""
    return get_stt_plugin(backend).factory(common, options, audio_source_factory)
