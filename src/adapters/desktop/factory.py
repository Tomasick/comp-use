"""Factory selecting the OS desktop backend (`hyprland` or `windows`)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from adapters.desktop.adapter import DesktopBridgeAdapter
from adapters.desktop.tcp_client import TcpBridgeClient
from adapters.desktop.unix_client import UnixBridgeClient
from core.prompt import HYPRLAND_PROFILE, WINDOWS_PROFILE
from core.types import DesktopProfile, HarnessConfig

VALID_BACKENDS = frozenset({"auto", "hyprland", "windows"})


class StartableBridge(Protocol):
    """Bridge transport contract supporting daemon startup and shutdown."""

    def start(self) -> None: ...

    def request(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def set_abort_handler(self, callback: Callable[[str], None] | None) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class DesktopBackend:
    """Bundled transport, OS-independent adapter, and OS prompt profile."""

    name: str
    transport: StartableBridge
    adapter: DesktopBridgeAdapter
    profile: DesktopProfile


def resolve_backend_name(backend: str, *, platform: str | None = None) -> str:
    """Resolve `'auto'` into `'windows'` or `'hyprland'` for the target platform."""
    norm = backend.strip().lower()
    if norm not in VALID_BACKENDS:
        raise ValueError(f"invalid backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}")
    if norm != "auto":
        return norm
    plat = platform if platform is not None else sys.platform
    return "windows" if plat == "win32" else "hyprland"


def create_desktop_backend(
    backend: str = "auto",
    *,
    monitor_name: str | None = None,
    config: HarnessConfig | None = None,
    platform: str | None = None,
) -> DesktopBackend:
    """Instantiate the desktop bridge transport, adapter, and OS prompt profile."""
    cfg = config or HarnessConfig()
    name = resolve_backend_name(backend, platform=platform)
    if name == "windows":
        transport: StartableBridge = TcpBridgeClient(
            double_esc_ms=cfg.double_esc_ms,
            mouse_override=cfg.mouse_override,
            click_mode=cfg.windows_click_mode,
        )
        profile = WINDOWS_PROFILE
    else:
        unix_transport = UnixBridgeClient(
            double_esc_ms=cfg.double_esc_ms,
            mouse_override=cfg.mouse_override,
        )
        unix_transport.cursor_park = cfg.cursor_park
        transport = unix_transport
        profile = HYPRLAND_PROFILE
    adapter = DesktopBridgeAdapter(transport, monitor_name=monitor_name, config=cfg)
    return DesktopBackend(name=name, transport=transport, adapter=adapter, profile=profile)
