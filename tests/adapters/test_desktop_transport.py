"""Cross-platform unit tests for bridge NDJSON transport (TCP loopback)."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from adapters.desktop.tcp_client import TcpBridgeClient
from adapters.desktop.transport import BridgeError, StreamBridgeClient, compute_request_timeout
from adapters.desktop.unix_client import UnixBridgeClient


def _send_line(sock: socket.socket, payload: dict[str, Any]) -> None:
    sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))


def _tcp_socketpair() -> tuple[socket.socket, socket.socket]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("127.0.0.1", port))
    server, _ = listener.accept()
    listener.close()
    return client, server


def _serve_delayed_pair(server_sock: socket.socket, server_log: list[dict[str, Any]]) -> None:
    buf = b""
    while len(server_log) < 2:
        chunk = server_sock.recv(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            req = json.loads(raw.decode("utf-8"))
            server_log.append(req)
            if len(server_log) == 1:
                time.sleep(0.2)
                _send_line(server_sock, {"event": "abort", "reason": "double_esc"})
                _send_line(server_sock, {"id": req["id"], "ok": True, "data": {"n": 1}})
            else:
                _send_line(server_sock, {"id": req["id"], "ok": True, "data": {"n": 2}})


class DesktopTransportTest(unittest.TestCase):
    def test_compute_request_timeout_scales_for_type_text(self) -> None:
        self.assertEqual(compute_request_timeout({"cmd": "capture"}, 5.0), 5.0)
        self.assertEqual(compute_request_timeout({"cmd": "click"}, 3.0), 3.0)
        short = compute_request_timeout({"cmd": "type_text", "text": "hello"}, 5.0)
        long_t = compute_request_timeout({"cmd": "type_text", "text": "a" * 100}, 5.0)
        delayed = compute_request_timeout(
            {"cmd": "type_text", "text": "a" * 100, "delay_ms": 50}, 5.0
        )
        self.assertGreater(short, 5.0)
        self.assertGreater(long_t, short)
        self.assertGreater(delayed, long_t)
        self.assertLessEqual(
            compute_request_timeout({"cmd": "type_text", "text": "a" * 5000}, 5.0), 60.0
        )

    def test_request_discards_stale_reply_by_id_and_delivers_abort_event(self) -> None:
        client_sock, server_sock = _tcp_socketpair()
        client = StreamBridgeClient(request_timeout_s=0.1)
        client._sock = client_sock
        aborts: list[str] = []
        client.set_abort_handler(aborts.append)
        client._start_reader()

        server_log: list[dict[str, Any]] = []
        srv = threading.Thread(
            target=_serve_delayed_pair, args=(server_sock, server_log), daemon=True
        )
        srv.start()
        try:
            payload1 = {"cmd": "capture"}
            with self.assertRaises(BridgeError):
                client.request(payload1)
            self.assertNotIn("id", payload1)

            time.sleep(0.25)
            reply2 = client.request({"cmd": "monitors"})
            self.assertEqual(reply2, {"n": 2})
            self.assertEqual([req["id"] for req in server_log], [1, 2])
            self.assertEqual(aborts, ["double_esc"])
        finally:
            client._closed.set()
            client_sock.close()
            server_sock.close()
            srv.join(timeout=1.0)
            if client._reader_thread is not None:
                client._reader_thread.join(timeout=1.0)

    def test_tcp_and_unix_start_clean_up_on_error(self) -> None:
        unix_client = UnixBridgeClient(startup_timeout_s=0.05)
        closed_unix: list[bool] = []
        with (
            patch.object(unix_client, "_spawn_daemon"),
            patch.object(unix_client, "_wait_and_connect", side_effect=BridgeError("boom")),
            patch.object(unix_client, "close", side_effect=lambda: closed_unix.append(True)),
            self.assertRaises(BridgeError),
        ):
            unix_client.start()
        self.assertEqual(closed_unix, [True])

        tcp_client = TcpBridgeClient(startup_timeout_s=0.05)
        closed_tcp: list[bool] = []
        with (
            patch.object(tcp_client, "_spawn_daemon"),
            patch.object(tcp_client, "_read_bound_port", side_effect=BridgeError("boom")),
            patch.object(tcp_client, "close", side_effect=lambda: closed_tcp.append(True)),
            self.assertRaises(BridgeError),
        ):
            tcp_client.start()
        self.assertEqual(closed_tcp, [True])

    def test_request_wraps_broken_pipe_in_bridge_error(self) -> None:
        client = StreamBridgeClient(request_timeout_s=0.1)
        broken_sock = MagicMock(spec=socket.socket)
        broken_sock.sendall.side_effect = BrokenPipeError(32, "Broken pipe")
        client._sock = broken_sock
        with self.assertRaises(BridgeError) as ctx:
            client.request({"cmd": "release_all"})
        self.assertIn("write failed", str(ctx.exception))

    def test_unix_spawn_daemon_uses_new_session(self) -> None:
        client = UnixBridgeClient(
            binary_path=Path("/fake/wayland-bridge"),
            socket_path=Path("/tmp/fake-bridge.sock"),  # noqa: S108 - mocked, never created
        )
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "unlink"),
            patch("adapters.desktop.unix_client.subprocess.Popen") as popen,
        ):
            client._spawn_daemon()
        popen.assert_called_once()
        self.assertTrue(popen.call_args.kwargs.get("start_new_session"))


if __name__ == "__main__":
    unittest.main()
