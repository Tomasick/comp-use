"""Unit tests for the Layer 1 `DesktopBridgeAdapter` and backend factory."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adapters.desktop import DesktopBridgeAdapter, create_desktop_backend, resolve_backend_name
from adapters.desktop.tcp_client import build_windows_bridge_cmd
from adapters.desktop.transport import BridgeError
from adapters.desktop.unix_client import build_bridge_cmd
from core.types import (
    DEFAULT_CANVAS_H,
    DEFAULT_CANVAS_W,
    DEFAULT_IMAGE_TOKENS,
    QWEN4_VIT_FACTOR,
    HarnessConfig,
    RilEvent,
    RilText,
)

SAMPLE_BMP = "/run/user/1000/comp-use-bridge/frame_00.bmp"


class FakeBridgeTransport:
    def __init__(self, monitors: list[dict[str, Any]]) -> None:
        self.monitors = monitors
        self.commands: list[dict[str, Any]] = []
        self.abort_cb: Callable[[str], None] | None = None
        self.closed = False
        self.next_capture: dict[str, Any] = {
            "path": SAMPLE_BMP,
            "changed": True,
            "taken_ms": 4.2,
            "cursor": [960, 720],
        }

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.commands.append(payload)
        cmd = payload.get("cmd")
        if cmd == "monitors":
            return {"monitors": self.monitors}
        if cmd == "capture":
            return dict(self.next_capture)
        return {}

    def set_abort_handler(self, callback: Callable[[str], None] | None) -> None:
        self.abort_cb = callback

    def close(self) -> None:
        self.closed = True


_MONITORS = [
    {
        "name": "HDMI-A-1",
        "width": 1920,
        "height": 1080,
        "x": 0,
        "y": 180,
        "scale": 1.0,
        "focused": True,
        "disabled": False,
    },
    {
        "name": "DP-1",
        "width": 2880,
        "height": 1620,
        "x": 1920,
        "y": 0,
        "scale": 1.5,
        "focused": False,
        "disabled": False,
    },
]


class DesktopAdapterTest(unittest.TestCase):
    def test_selects_focused_or_named_monitor_and_rejects_missing(self) -> None:
        transport = FakeBridgeTransport(_MONITORS)
        adapter = DesktopBridgeAdapter(transport)
        mon, box = adapter.refresh_monitors()
        self.assertEqual(mon.name, "HDMI-A-1")
        self.assertEqual(
            (box.canvas_w, box.canvas_h, box.content_h),
            (DEFAULT_CANVAS_W, DEFAULT_CANVAS_H, DEFAULT_CANVAS_H),
        )

        named = DesktopBridgeAdapter(transport, monitor_name="DP-1")
        mon2, _ = named.refresh_monitors()
        self.assertEqual(mon2.name, "DP-1")
        self.assertEqual((mon2.logical_w, mon2.logical_h), (1920, 1080))

        missing = DesktopBridgeAdapter(transport, monitor_name="NOPE-1")
        with self.assertRaises(ValueError):
            missing.refresh_monitors()

    def test_windows_physical_scale_and_dpi_scale(self) -> None:
        win_mons = [
            {
                "name": "DISPLAY1",
                "width": 2560,
                "height": 1440,
                "x": 0,
                "y": 0,
                "scale": 1.0,
                "dpi_scale": 1.25,
                "focused": True,
                "disabled": False,
            },
            {
                "name": "DISPLAY2",
                "width": 1920,
                "height": 1080,
                "x": -1920,
                "y": 0,
                "scale": 1.0,
                "dpi_scale": 1.0,
                "focused": False,
                "disabled": False,
            },
        ]
        transport = FakeBridgeTransport(win_mons)
        adapter = DesktopBridgeAdapter(transport)
        mon, _ = adapter.refresh_monitors()
        self.assertEqual((mon.logical_w, mon.logical_h), (2560, 1440))
        self.assertEqual(mon.dpi_scale, 1.25)

        left = DesktopBridgeAdapter(transport, monitor_name="DISPLAY2")
        left.refresh_monitors()
        left.execute(RilEvent("click", ("0", "0")))
        self.assertEqual(transport.commands[-1]["x"], -1920)
        self.assertEqual(transport.commands[-1]["y"], 0)

    def test_capture_handles_changed_and_unchanged_frames(self) -> None:
        transport = FakeBridgeTransport(_MONITORS)
        adapter = DesktopBridgeAdapter(transport)
        frame = adapter.capture()
        self.assertTrue(frame.changed)
        self.assertEqual(frame.path, SAMPLE_BMP)
        self.assertEqual(frame.image_tokens, DEFAULT_IMAGE_TOKENS)
        custom = DesktopBridgeAdapter(transport, config=HarnessConfig(canvas_w=1344, canvas_h=768))
        custom_frame = custom.capture()
        self.assertEqual(
            custom_frame.image_tokens, (1344 // QWEN4_VIT_FACTOR) * (768 // QWEN4_VIT_FACTOR)
        )
        self.assertIsNotNone(frame.pointer)

        transport.next_capture = {
            "path": None,
            "changed": False,
            "taken_ms": 1.1,
            "cursor": [960, 720],
        }
        static = adapter.capture()
        self.assertFalse(static.changed)
        self.assertIsNone(static.path)
        self.assertNotIn("probe_only", transport.commands[-1])
        self.assertNotIn("encode_cached", transport.commands[-1])

        transport.next_capture = {
            "path": None,
            "changed": True,
            "taken_ms": 1.4,
            "cursor": [960, 720],
        }
        probed = adapter.capture(probe_only=True)
        self.assertTrue(probed.changed)
        self.assertIsNone(probed.path)
        self.assertTrue(transport.commands[-1]["probe_only"])

    def test_execute_maps_letterbox_padding_offset_and_scale(self) -> None:
        transport = FakeBridgeTransport(_MONITORS)
        adapter = DesktopBridgeAdapter(transport)
        adapter.refresh_monitors()
        adapter.execute(RilEvent("click", ("0", "1000")))
        self.assertEqual(
            transport.commands[-1],
            {"cmd": "click", "x": 0, "y": 1259, "button": 1, "count": 1, "held": []},
        )
        adapter.execute(RilEvent("click", ("500", "500"), ("shift", "ctrl")))
        self.assertEqual(
            transport.commands[-1],
            {
                "cmd": "click",
                "x": 960,
                "y": 720,
                "button": 1,
                "count": 1,
                "held": ["shift", "ctrl"],
            },
        )
        dp = DesktopBridgeAdapter(transport, monitor_name="DP-1")
        dp.refresh_monitors()
        dp.execute(RilEvent("drag", ("0", "0", "1000", "1000"), ("alt",)))
        self.assertEqual(
            transport.commands[-1],
            {"cmd": "drag", "x1": 1920, "y1": 0, "x2": 3839, "y2": 1079, "held": ["alt"]},
        )

    def test_execute_dispatches_keyboard_scroll_text_and_done(self) -> None:
        transport = FakeBridgeTransport(_MONITORS)
        adapter = DesktopBridgeAdapter(transport)
        adapter.refresh_monitors()
        adapter.execute(RilEvent("scroll", ("-5", "640", "360")))
        self.assertEqual(transport.commands[-1]["delta"], -5)
        adapter.execute(RilEvent("key", ("super", "space")))
        self.assertEqual(
            transport.commands[-1], {"cmd": "key", "keys": ["super", "space"], "held": []}
        )
        adapter.execute(RilText("Привет!"))
        self.assertEqual(
            transport.commands[-1], {"cmd": "type_text", "text": "Привет!", "delay_ms": 0}
        )
        adapter.execute(RilEvent("done", ("ok",)))
        self.assertEqual(transport.commands[-1], {"cmd": "release_all"})

    def test_double_esc_abort_and_backend_factory(self) -> None:
        reasons: list[str] = []
        transport = FakeBridgeTransport(_MONITORS)
        DesktopBridgeAdapter(transport, on_abort=reasons.append)
        assert transport.abort_cb is not None
        transport.abort_cb("double_esc")
        self.assertEqual(reasons, ["double_esc"])

        self.assertEqual(resolve_backend_name("auto", platform="win32"), "windows")
        self.assertEqual(resolve_backend_name("auto", platform="linux"), "hyprland")
        self.assertEqual(resolve_backend_name("windows", platform="linux"), "windows")
        win_backend = create_desktop_backend("windows")
        self.assertEqual(win_backend.profile.os_id, "windows")
        lin_backend = create_desktop_backend("hyprland")
        self.assertEqual(lin_backend.profile.os_id, "hyprland")

        cmd_off = build_bridge_cmd(
            Path("/bin/bridge"), Path("/run/user/1000/b.sock"), double_esc_ms=300
        )
        self.assertIn("--no-mouse-override", cmd_off)
        win_cmd = build_windows_bridge_cmd(Path("windows-bridge.exe"), mouse_override=True)
        self.assertIn("--mouse-override", win_cmd)
        self.assertIn("--port", win_cmd)

    def test_close_suppresses_release_errors_and_closes_transport(self) -> None:
        for exc in (BridgeError("pipe dead"), BrokenPipeError(32, "Broken pipe")):
            transport = FakeBridgeTransport(_MONITORS)

            def _fail_release(payload: dict[str, Any], err: Exception = exc) -> dict[str, Any]:
                if payload.get("cmd") == "release_all":
                    raise err
                return {}

            transport.request = _fail_release  # type: ignore[method-assign] - test double override
            adapter = DesktopBridgeAdapter(transport)
            adapter.close()
            self.assertTrue(transport.closed)


if __name__ == "__main__":
    unittest.main()
