"""Shared NDJSON socket transport protocol and base client for native desktop bridges."""

from __future__ import annotations

import contextlib
import json
import queue
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol


class BridgeError(RuntimeError):
    """Raised when a native desktop bridge fails to start, disconnects, or rejects a command."""


class BridgeTransport(Protocol):
    """Abstract IPC transport so `DesktopBridgeAdapter` is testable without an OS display."""

    def request(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def set_abort_handler(self, callback: Callable[[str], None] | None) -> None: ...

    def close(self) -> None: ...


def resolve_bridge_binary(repo_root: Path, crate_name: str, bin_name: str) -> Path:
    """Prefer Cargo workspace `native/target/release/<bin>`, falling back to crate target dir."""
    workspace_bin = repo_root / "native" / "target" / "release" / bin_name
    if workspace_bin.is_file():
        return workspace_bin
    crate_bin = repo_root / "native" / crate_name / "target" / "release" / bin_name
    if crate_bin.is_file():
        return crate_bin
    return workspace_bin


def compute_request_timeout(payload: dict[str, Any], default_s: float) -> float:
    """Scale request timeout for `type_text` so long key-by-key typing never desyncs IPC."""
    if payload.get("cmd") != "type_text":
        return default_s
    text_len = len(str(payload.get("text", "")))
    delay_ms = max(0, int(payload.get("delay_ms", 0) or 0))
    per_char_s = max(0.03, delay_ms / 1000.0 + 0.025)
    return max(default_s, min(60.0, default_s + text_len * per_char_s))


class StreamBridgeClient:
    """Base NDJSON request/reply + async push client over a connected stream socket."""

    def __init__(self, *, startup_timeout_s: float = 5.0, request_timeout_s: float = 5.0) -> None:
        self._startup_timeout_s = startup_timeout_s
        self._request_timeout_s = request_timeout_s
        self._next_id = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._write_lock = threading.Lock()
        self._replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._abort_handler: Callable[[str], None] | None = None
        self._closed = threading.Event()
        self._reader_thread: threading.Thread | None = None

    def _start_reader(self) -> None:
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

    def _read_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        buf = b""
        try:
            while not self._closed.is_set():
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    self._handle_line(raw)
        except OSError:
            pass
        finally:
            self._replies.put(None)

    def _handle_line(self, raw: bytes) -> None:
        if not raw.strip():
            return
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if msg.get("event") == "abort":
            handler = self._abort_handler
            if handler is not None:
                handler(str(msg.get("reason", "double_esc")))
            return
        self._replies.put(msg)

    def set_abort_handler(self, callback: Callable[[str], None] | None) -> None:
        self._abort_handler = callback

    def _wait_for_reply(self, req_id: int, cmd: Any, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BridgeError(f"timed out waiting for reply to {cmd}")
            try:
                reply = self._replies.get(timeout=remaining)
            except queue.Empty as exc:
                raise BridgeError(f"timed out waiting for reply to {cmd}") from exc
            if reply is None:
                raise BridgeError("desktop bridge connection closed")
            reply_id = reply.get("id")
            if reply_id is not None and reply_id != req_id:
                continue
            return reply

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._sock is None:
            raise BridgeError("desktop bridge is not connected")
        timeout_s = compute_request_timeout(payload, self._request_timeout_s)
        with self._write_lock:
            self._next_id += 1
            req_id = self._next_id
            wire_payload = {**payload, "id": req_id}
            encoded = (json.dumps(wire_payload, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                self._sock.sendall(encoded)
            except OSError as exc:
                raise BridgeError(f"desktop bridge write failed: {exc}") from exc
            reply = self._wait_for_reply(req_id, payload.get("cmd"), timeout_s)
        if not reply.get("ok"):
            raise BridgeError(str(reply.get("error", "unknown bridge error")))
        data = reply.get("data")
        return data if isinstance(data, dict) else {}

    def _cleanup_streams(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            self._proc = None

    def close(self) -> None:
        if self._closed.is_set():
            return
        if self._sock is not None:
            with contextlib.suppress(BridgeError, OSError):
                self.request({"cmd": "shutdown"})
        self._closed.set()
        self._cleanup_streams()
