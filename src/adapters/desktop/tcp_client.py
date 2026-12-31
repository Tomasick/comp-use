"""Windows/cross-platform loopback TCP client for `windows-bridge.exe`."""

from __future__ import annotations

import json
import os
import queue
import secrets
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import IO

from adapters.desktop.job_object import ChildProcessJob
from adapters.desktop.transport import BridgeError, StreamBridgeClient, resolve_bridge_binary

BRIDGE_ENV_AUTH = "COMP_USE_BRIDGE_TOKEN"  # env var name, not a secret


def build_windows_bridge_cmd(
    binary_path: Path,
    *,
    double_esc_ms: int = 450,
    mouse_override: bool = False,
    click_mode: str = "mouse",
) -> list[str]:
    """Build the argv list used to launch `windows-bridge.exe`."""
    cmd = [
        str(binary_path),
        "--port",
        "0",
        "--double-esc-ms",
        str(double_esc_ms),
        "--click-mode",
        click_mode,
    ]
    cmd.append("--mouse-override" if mouse_override else "--no-mouse-override")
    return cmd


def _drain_stream_lines(stream: IO[bytes] | None, target: queue.Queue[bytes | None]) -> None:
    if stream is None:
        target.put(None)
        return
    try:
        for line in iter(stream.readline, b""):
            target.put(line)
    except (OSError, ValueError):
        return
    finally:
        target.put(None)


def _drain_stderr(stream: IO[bytes] | None, ring: deque[str]) -> None:
    if stream is None:
        return
    try:
        for raw in iter(stream.readline, b""):
            text = raw.decode("utf-8", "replace").strip()
            if text:
                ring.append(text)
    except (OSError, ValueError):
        return


class TcpBridgeClient(StreamBridgeClient):
    """Spawns `windows-bridge.exe` on `127.0.0.1:0`, authenticates via token, and speaks NDJSON."""

    def __init__(
        self,
        *,
        binary_path: Path | None = None,
        double_esc_ms: int = 450,
        mouse_override: bool = False,
        click_mode: str = "mouse",
        startup_timeout_s: float = 8.0,
        request_timeout_s: float = 5.0,
    ) -> None:
        super().__init__(startup_timeout_s=startup_timeout_s, request_timeout_s=request_timeout_s)
        repo_root = Path(__file__).resolve().parents[3]
        self.binary_path = binary_path or resolve_bridge_binary(
            repo_root, "windows-bridge", "windows-bridge.exe"
        )
        self.double_esc_ms = double_esc_ms
        self.mouse_override = mouse_override
        self.click_mode = click_mode
        self._token = secrets.token_hex(32)
        self._stderr: deque[str] = deque(maxlen=64)
        self._job = ChildProcessJob()

    def start(self) -> None:
        """Spawn the bridge, read its loopback port, connect, and complete token auth."""
        self._spawn_daemon()
        try:
            port = self._read_bound_port()
            self._connect_tcp(port)
            self._start_reader()
            self.request({"cmd": "auth", "token": self._token})
        except BaseException:
            self.close()
            raise

    def _spawn_daemon(self) -> None:
        if not self.binary_path.is_file():
            raise BridgeError(f"windows-bridge binary not found: {self.binary_path}")
        cmd = build_windows_bridge_cmd(
            self.binary_path,
            double_esc_ms=self.double_esc_ms,
            mouse_override=self.mouse_override,
            click_mode=self.click_mode,
        )
        env = {**os.environ, BRIDGE_ENV_AUTH: self._token}
        self._stderr.clear()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._job.assign(self._proc)
        threading.Thread(
            target=_drain_stderr, args=(self._proc.stderr, self._stderr), daemon=True
        ).start()

    def _read_bound_port(self) -> int:
        if self._proc is None or self._proc.stdout is None:
            raise BridgeError("windows-bridge stdout is unavailable")
        lines: queue.Queue[bytes | None] = queue.Queue()
        threading.Thread(
            target=_drain_stream_lines, args=(self._proc.stdout, lines), daemon=True
        ).start()
        deadline = time.monotonic() + self._startup_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = " | ".join(self._stderr)
                raise BridgeError(f"timed out waiting for windows-bridge port. {detail}".strip())
            try:
                raw = lines.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue
            if raw is None:
                detail = " | ".join(self._stderr)
                raise BridgeError(f"windows-bridge exited before reporting port. {detail}".strip())
            try:
                msg = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            port = msg.get("port")
            if isinstance(port, int) and 0 < port < 65536:
                return port

    def _connect_tcp(self, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.connect(("127.0.0.1", port))
        except OSError as exc:
            sock.close()
            raise BridgeError(
                f"failed to connect to windows-bridge on 127.0.0.1:{port}: {exc}"
            ) from exc
        self._sock = sock

    def close(self) -> None:
        super().close()
        self._job.close()
