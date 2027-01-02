"""Layer 1 OS-independent desktop adapter backed by a `BridgeTransport`."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from adapters.desktop.transport import BridgeError, BridgeTransport
from adapters.desktop.types import (
    CLICK_BUTTONS,
    CapturedFrame,
    ExecResult,
    parse_float_pair,
    select_monitor,
    wrap_exec_reply,
)
from core.coords import (
    QWEN4_VIT_FACTOR,
    compute_letterbox,
    logical_to_model,
    model_to_logical,
)
from core.trace import mono_ns
from core.types import HarnessConfig, LetterboxSpec, MonitorGeometry, RilEvent, RilStep, RilText


class DesktopBridgeAdapter:
    """Translates Layer 0 RIL actions and captures into native bridge NDJSON IPC calls."""

    def __init__(
        self,
        transport: BridgeTransport,
        *,
        monitor_name: str | None = None,
        config: HarnessConfig | None = None,
        on_abort: Callable[[str], None] | None = None,
    ) -> None:
        self._transport = transport
        self._monitor_name = monitor_name
        self._config = config or HarnessConfig()
        self.monitor: MonitorGeometry | None = None
        self.box: LetterboxSpec | None = None
        if on_abort is not None:
            self._transport.set_abort_handler(on_abort)

    def refresh_monitors(self) -> tuple[MonitorGeometry, LetterboxSpec]:
        """Fetch active monitor geometry from the bridge and compute letterbox parameters."""
        data = self._transport.request({"cmd": "monitors"})
        raw_monitors = data.get("monitors")
        if not isinstance(raw_monitors, list):
            raise ValueError("bridge returned malformed monitor list")
        monitor = select_monitor(raw_monitors, self._monitor_name)
        box = compute_letterbox(
            monitor,
            target_w=self._config.canvas_w,
            target_h=self._config.canvas_h,
            active_w=self._config.active_w,
            active_h=self._config.active_h,
        )
        self.monitor = monitor
        self.box = box
        return monitor, box

    def _ensure_geometry(self) -> tuple[MonitorGeometry, LetterboxSpec]:
        if self.monitor is None or self.box is None:
            return self.refresh_monitors()
        return self.monitor, self.box

    def _decode_capture(self, data: dict[str, Any], t0: int, t1: int) -> CapturedFrame:
        monitor, box = self._ensure_geometry()
        raw_cursor = data.get("cursor")
        pointer = (
            logical_to_model(float(raw_cursor[0]), float(raw_cursor[1]), monitor, box)
            if isinstance(raw_cursor, list) and len(raw_cursor) == 2
            else None
        )
        changed = bool(data.get("changed", False))
        cap_trace: dict[str, Any] = {"marks": {"cli_cap_start": t0, "cli_cap_end": t1}, "spans": []}
        remote = data.get("trace")
        if isinstance(remote, dict):
            cap_trace["spans"].extend(remote.get("spans", []))
            cap_trace["marks"].update(remote.get("marks", {}))
        raw_path = data.get("path")
        raw_thumb = data.get("thumb_path")
        raw_roi = data.get("roi_changed")
        raw_pct = data.get("changed_pct")
        raw_win = data.get("window_sig")
        img_tokens = max(1, round(box.canvas_w / QWEN4_VIT_FACTOR)) * max(
            1, round(box.canvas_h / QWEN4_VIT_FACTOR)
        )
        tw, th = self._config.thumb_w, self._config.thumb_h
        thumb_tokens = (
            max(1, round(tw / QWEN4_VIT_FACTOR)) * max(1, round(th / QWEN4_VIT_FACTOR))
            if tw > 0 and th > 0
            else 144
        )
        return CapturedFrame(
            path=str(raw_path) if changed and raw_path is not None else None,
            changed=changed,
            taken_ms=float(data.get("taken_ms", 0.0)),
            pointer=pointer,
            monitor=monitor,
            box=box,
            trace=cap_trace,
            image_tokens=img_tokens,
            thumb_path=str(raw_thumb) if changed and raw_thumb is not None else None,
            thumb_tokens=thumb_tokens,
            roi_changed=bool(raw_roi) if raw_roi is not None else None,
            changed_pct=(
                float(raw_pct)
                if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool)
                else None
            ),
            window_sig=raw_win if isinstance(raw_win, str) and raw_win else None,
        )

    def capture(
        self,
        *,
        force: bool = False,
        probe_only: bool = False,
        encode_cached: bool = False,
        focus: tuple[int, int] | None = None,
        focus_radius: int = 16,
    ) -> CapturedFrame:
        """Capture the target monitor into a 24-bit BGR BMP (or probe/encode-cached)."""
        monitor, box = self._ensure_geometry()
        t0 = mono_ns()
        payload: dict[str, Any] = {
            "cmd": "capture",
            "monitor": monitor.name,
            "canvas_w": box.canvas_w,
            "canvas_h": box.canvas_h,
            "active_w": box.content_w + 2 * box.pad_x,
            "active_h": box.content_h + 2 * box.pad_y,
            "force": force,
        }
        if probe_only:
            payload["probe_only"] = True
        if encode_cached:
            payload["encode_cached"] = True
        payload["capture_format"] = self._config.capture_format
        if not probe_only and self._config.thumb_w > 0 and self._config.thumb_h > 0:
            payload["thumb_w"] = self._config.thumb_w
            payload["thumb_h"] = self._config.thumb_h
        if focus is not None:
            pt = model_to_logical(focus[0], focus[1], monitor, box)
            payload["focus"] = [pt.x, pt.y]
            payload["focus_radius"] = focus_radius
        return self._decode_capture(self._transport.request(payload), t0, mono_ns())

    def _map_point(self, args: tuple[str, ...], start: int) -> tuple[int, int] | None:
        pair = parse_float_pair(args, start)
        if pair is None:
            return None
        monitor, box = self._ensure_geometry()
        pt = model_to_logical(pair[0], pair[1], monitor, box)
        return pt.x, pt.y

    def _wrap_reply(
        self, reply: dict[str, Any], map_span: tuple[int, int], payload: dict[str, Any]
    ) -> ExecResult:
        return wrap_exec_reply(reply, map_span, payload)

    def _send_button_event(self, event: RilEvent) -> ExecResult:
        t_map = mono_ns()
        pos = self._map_point(event.args, 0)
        map_dur = mono_ns() - t_map
        payload: dict[str, Any] = {
            "cmd": "button",
            "button": 1,
            "down": event.name == "mousedown",
            "x": pos[0] if pos else None,
            "y": pos[1] if pos else None,
            "held": list(event.held),
        }
        return self._wrap_reply(self._transport.request(payload), (t_map, map_dur), payload)

    def _send_drag(self, event: RilEvent) -> ExecResult:
        t_map = mono_ns()
        p1 = self._map_point(event.args, 0)
        p2 = self._map_point(event.args, 2)
        map_dur = mono_ns() - t_map
        if p1 is None or p2 is None:
            return ExecResult()
        payload = {
            "cmd": "drag",
            "x1": p1[0],
            "y1": p1[1],
            "x2": p2[0],
            "y2": p2[1],
            "held": list(event.held),
        }
        return self._wrap_reply(self._transport.request(payload), (t_map, map_dur), payload)

    def _send_scroll(self, event: RilEvent) -> ExecResult:
        if not event.args:
            return ExecResult()
        try:
            delta = round(float(event.args[0]))
        except ValueError:
            return ExecResult()
        t_map = mono_ns()
        pos = self._map_point(event.args, 1)
        map_dur = mono_ns() - t_map
        payload = {
            "cmd": "scroll",
            "delta": max(-10, min(10, delta)),
            "x": pos[0] if pos else None,
            "y": pos[1] if pos else None,
            "held": list(event.held),
        }
        return self._wrap_reply(self._transport.request(payload), (t_map, map_dur), payload)

    def _send_click(self, event: RilEvent) -> ExecResult:
        button, count = CLICK_BUTTONS[event.name]
        t_map = mono_ns()
        pos = self._map_point(event.args, 0)
        map_dur = mono_ns() - t_map
        payload = {
            "cmd": "click",
            "x": pos[0] if pos else None,
            "y": pos[1] if pos else None,
            "button": button,
            "count": count,
            "held": list(event.held),
        }
        return self._wrap_reply(self._transport.request(payload), (t_map, map_dur), payload)

    def _send_move(self, event: RilEvent) -> ExecResult:
        t_map = mono_ns()
        pos = self._map_point(event.args, 0)
        map_dur = mono_ns() - t_map
        if pos is None:
            return ExecResult()
        payload = {"cmd": "move", "x": pos[0], "y": pos[1]}
        return self._wrap_reply(self._transport.request(payload), (t_map, map_dur), payload)

    def _send_key_event(self, event: RilEvent) -> ExecResult:
        t_map = mono_ns()
        payload: dict[str, Any] = {"cmd": event.name, "keys": list(event.args)}
        if event.name == "key":
            payload["held"] = list(event.held)
        return self._wrap_reply(self._transport.request(payload), (t_map, 0), payload)

    def _release_step(self, _ev: RilEvent) -> ExecResult:
        self.release_all()
        return ExecResult()

    def _dispatch_event(self, event: RilEvent) -> ExecResult:
        handlers: dict[str, Callable[[RilEvent], ExecResult]] = {
            "move": self._send_move,
            "mousedown": self._send_button_event,
            "mouseup": self._send_button_event,
            "drag": self._send_drag,
            "scroll": self._send_scroll,
            "key": self._send_key_event,
            "keydown": self._send_key_event,
            "keyup": self._send_key_event,
            "done": self._release_step,
            "fail": self._release_step,
            "answer": self._release_step,
        }
        if event.name in CLICK_BUTTONS:
            return self._send_click(event)
        handler = handlers.get(event.name)
        return handler(event) if handler is not None else ExecResult()

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        """Execute one parsed `RilStep` over the bridge and return trace/payload."""
        if isinstance(step, RilText):
            t_map = mono_ns()
            payload: dict[str, Any] = {
                "cmd": "type_text",
                "text": step.text,
                "delay_ms": typing_delay_ms,
            }
            return self._wrap_reply(self._transport.request(payload), (t_map, 0), payload)
        if not isinstance(step, RilEvent):
            return ExecResult()
        return self._dispatch_event(step)

    def release_all(self) -> None:
        """Release every held key and mouse button."""
        self._transport.request({"cmd": "release_all"})

    def close(self) -> None:
        """Release held input and shut down the bridge transport."""
        try:
            with contextlib.suppress(BridgeError, OSError):
                self.release_all()
        finally:
            self._transport.close()
