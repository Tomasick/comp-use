"""OS-independent desktop bridge package (Layer 1)."""

from adapters.desktop.adapter import DesktopBridgeAdapter
from adapters.desktop.factory import DesktopBackend, create_desktop_backend, resolve_backend_name
from adapters.desktop.transport import BridgeError, BridgeTransport
from adapters.desktop.types import CapturedFrame, ExecResult

__all__ = [
    "BridgeError",
    "BridgeTransport",
    "CapturedFrame",
    "DesktopBackend",
    "DesktopBridgeAdapter",
    "ExecResult",
    "create_desktop_backend",
    "resolve_backend_name",
]
