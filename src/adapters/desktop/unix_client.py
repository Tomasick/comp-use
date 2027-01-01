"""Linux/Hyprland Unix domain socket client for `wayland-bridge`."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

from adapters.desktop.transport import BridgeError, StreamBridgeClient, resolve_bridge_binary


def build_bridge_cmd(
    binary_path: Path,
    socket_path: Path,
    *,
    double_esc_ms: int = 450,
    mouse_override: bool = False,
    cursor_park: str = "direct",
) -> list[str]:
    """Build the argv list used to launch `wayland-bridge`."""
    cmd = [
        str(binary_path),
        "--socket",
        str(socket_path),
        "--double-esc-ms",
        str(double_esc_ms),
        "--cursor-park",
        cursor_park,
    ]
    cmd.append("--mouse-override" if mouse_override else "--no-mouse-override")
    return cmd


class UnixBridgeClient(StreamBridgeClient):
    """Connects to the native Rust `wayland-bridge` daemon over a Unix NDJSON socket."""

    def __init__(
        self,
        *,
        binary_path: Path | None = None,
        socket_path: Path | None = None,
        double_esc_ms: int = 450,
        mouse_override: bool = False,
        startup_timeout_s: float = 5.0,
        request_timeout_s: float = 5.0,
    ) -> None:
        super().__init__(startup_timeout_s=startup_timeout_s, request_timeout_s=request_timeout_s)
        runtime_env = os.environ.get("XDG_RUNTIME_DIR")
        runtime_dir = Path(runtime_env) if runtime_env else Path.home() / ".cache"
        self.socket_path = socket_path or (runtime_dir / f"comp-use-bridge-{os.getpid()}.sock")
        repo_root = Path(__file__).resolve().parents[3]
        self.binary_path = binary_path or resolve_bridge_binary(
            repo_root, "wayland-bridge", "wayland-bridge"
        )
        self.double_esc_ms = double_esc_ms
        self.mouse_override = mouse_override
        self.cursor_park = "direct"

    def start(self) -> None:
        """Spawn the daemon and open the NDJSON Unix socket."""
        self._spawn_daemon()
        try:
            self._wait_and_connect()
        except BaseException:
            self.close()
            raise
        self._start_reader()

    def _spawn_daemon(self) -> None:
        if not self.binary_path.is_file():
            raise BridgeError(f"wayland-bridge binary not found: {self.binary_path}")
        self.socket_path.unlink(missing_ok=True)
        cmd = build_bridge_cmd(
            self.binary_path,
            self.socket_path,
            double_esc_ms=self.double_esc_ms,
            mouse_override=self.mouse_override,
            cursor_park=self.cursor_park,
        )
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )

    def _wait_and_connect(self) -> None:
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:
            raise BridgeError("AF_UNIX sockets are not supported on this platform")
        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                stderr = (
                    self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
                )
                raise BridgeError(f"wayland-bridge exited early: {stderr.strip()}")
            if self.socket_path.exists():
                sock = socket.socket(af_unix, socket.SOCK_STREAM)
                try:
                    sock.connect(str(self.socket_path))
                except OSError:
                    sock.close()
                    time.sleep(0.02)
                    continue
                self._sock = sock
                return
            time.sleep(0.02)
        raise BridgeError(f"timed out waiting for wayland-bridge socket: {self.socket_path}")

    def close(self) -> None:
        super().close()
        self.socket_path.unlink(missing_ok=True)
