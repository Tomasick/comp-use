"""Types and monitor selection helpers for `DesktopBridgeAdapter` (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.types import DEFAULT_IMAGE_TOKENS, LetterboxSpec, MonitorGeometry


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """One capture result pointing to an uncompressed 24-bit BGR BMP when changed."""

    path: str | None
    changed: bool
    taken_ms: float
    pointer: tuple[int, int] | None
    monitor: MonitorGeometry
    box: LetterboxSpec
    trace: dict[str, Any] | None = None
    image_tokens: int = DEFAULT_IMAGE_TOKENS
    thumb_path: str | None = None
    thumb_tokens: int = 144
    roi_changed: bool | None = None
    changed_pct: float | None = None
    window_sig: str | None = None


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Returned directly by `DesktopBridgeAdapter.execute()` without mutable side channels."""

    trace: dict[str, Any] | None = None
    payload: dict[str, Any] | None = None


def parse_monitor(raw: dict[str, Any]) -> MonitorGeometry:
    """Convert a bridge `monitors` JSON dict into `MonitorGeometry`."""
    scale = float(raw.get("scale") or 1.0)
    dpi_scale = float(raw.get("dpi_scale") or scale)
    return MonitorGeometry(
        name=str(raw["name"]),
        physical_w=int(raw["width"]),
        physical_h=int(raw["height"]),
        scale=scale,
        x=int(raw.get("x", 0)),
        y=int(raw.get("y", 0)),
        focused=bool(raw.get("focused", False)),
        dpi_scale=dpi_scale,
    )


def select_monitor(raw_monitors: list[dict[str, Any]], name: str | None) -> MonitorGeometry:
    """Pick the requested or focused active monitor."""
    active = [m for m in raw_monitors if not m.get("disabled")]
    if not active:
        raise ValueError("no active monitors reported by desktop bridge")
    if name is not None:
        for item in active:
            if item.get("name") == name:
                return parse_monitor(item)
        available = ", ".join(str(m.get("name")) for m in active)
        raise ValueError(f"monitor {name!r} not found (available: {available})")
    focused = next((m for m in active if m.get("focused")), active[0])
    return parse_monitor(focused)


CLICK_BUTTONS: dict[str, tuple[int, int]] = {
    "click": (1, 1),
    "right": (3, 1),
    "middle": (2, 1),
    "double": (1, 2),
    "triple": (1, 3),
}


def wrap_exec_reply(
    reply: dict[str, Any], map_span: tuple[int, int], payload: dict[str, Any]
) -> ExecResult:
    """Combine client coord-map span with bridge trace spans into `ExecResult`."""
    spans: list[dict[str, Any]] = [
        {
            "name": "exec_coord_map",
            "proc": "client",
            "start_ns": map_span[0],
            "dur_ns": map_span[1],
        }
    ]
    marks: dict[str, int] = {}
    remote = reply.get("trace")
    if isinstance(remote, dict):
        spans.extend(remote.get("spans", []))
        marks.update(remote.get("marks", {}))
    return ExecResult(trace={"spans": spans, "marks": marks}, payload=payload)


def parse_float_pair(args: tuple[str, ...], start: int) -> tuple[float, float] | None:
    """Parse two consecutive float arguments starting at `start`."""
    if len(args) < start + 2:
        return None
    try:
        return float(args[start]), float(args[start + 1])
    except ValueError:
        return None
