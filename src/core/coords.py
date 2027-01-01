"""Aspect-preserving letterbox coordinate mapping for Qwen4 and desktop monitors."""

from __future__ import annotations

from core.types import (
    DEFAULT_CANVAS_H as DEFAULT_CANVAS_H,
)
from core.types import (
    DEFAULT_CANVAS_W as DEFAULT_CANVAS_W,
)
from core.types import (
    QWEN4_VIT_FACTOR as QWEN4_VIT_FACTOR,
)
from core.types import (
    LetterboxSpec,
    LogicalPoint,
    MonitorGeometry,
    RilEvent,
    RilStep,
)

COORD_MAX = 1000
FULL_BLEED_ASPECT_TOL = 0.03
_ONE_POINT_EVENTS = frozenset(
    {"click", "right", "middle", "double", "triple", "move", "mousedown", "mouseup"}
)
_BARE_POINTER_ACTIONS = frozenset({"click", "right", "mousedown", "mouseup", "scroll"})


def compute_letterbox(
    monitor: MonitorGeometry,
    *,
    target_w: int = DEFAULT_CANVAS_W,
    target_h: int = DEFAULT_CANVAS_H,
    active_w: int | None = None,
    active_h: int | None = None,
) -> LetterboxSpec:
    """Fit a monitor's logical frame into `active_w x active_h` inside a 16-aligned canvas.

    For 16:9 monitors with the defaults (1536x864, exact 16:9), snaps to full-bleed
    edge-to-edge (`pad_x == pad_y == 0`, `scale_x == scale_y`) with zero black bars.
    """
    eff_active_w = target_w if active_w is None else active_w
    eff_active_h = target_h if active_h is None else active_h
    if target_w <= 0 or target_h <= 0 or target_w % 16 != 0 or target_h % 16 != 0:
        raise ValueError(f"target canvas must be positive multiples of 16: {target_w}x{target_h}")
    if not (0 < eff_active_w <= target_w):
        raise ValueError(f"active_w ({eff_active_w}) must be in 1..{target_w}")
    if not (0 < eff_active_h <= target_h):
        raise ValueError(f"active_h ({eff_active_h}) must be in 1..{target_h}")

    scale = min(eff_active_w / monitor.logical_w, eff_active_h / monitor.logical_h)
    src_aspect = monitor.logical_w / monitor.logical_h
    dst_aspect = eff_active_w / eff_active_h
    if abs((src_aspect / dst_aspect) - 1.0) <= FULL_BLEED_ASPECT_TOL:
        content_w, content_h = eff_active_w, eff_active_h
    else:
        content_w = max(1, min(eff_active_w, round(monitor.logical_w * scale)))
        content_h = max(1, min(eff_active_h, round(monitor.logical_h * scale)))
    pad_x = (eff_active_w - content_w) // 2
    pad_y = (eff_active_h - content_h) // 2
    return LetterboxSpec(
        canvas_w=target_w,
        canvas_h=target_h,
        content_w=content_w,
        content_h=content_h,
        pad_x=pad_x,
        pad_y=pad_y,
        scale=scale,
    )


def model_to_logical(
    mx: float,
    my: float,
    monitor: MonitorGeometry,
    box: LetterboxSpec,
) -> LogicalPoint:
    """Convert normalized `0..1000` model coordinates to global desktop logical coordinates.

    Clamps points that fall into letterbox padding onto the nearest valid pixel of the active
    monitor content.
    """
    canvas_x = min(max(mx / COORD_MAX, 0.0), 1.0) * max(1, box.canvas_w - 1)
    canvas_y = min(max(my / COORD_MAX, 0.0), 1.0) * max(1, box.canvas_h - 1)
    cx = min(max(canvas_x - box.pad_x, 0.0), float(box.content_w - 1))
    cy = min(max(canvas_y - box.pad_y, 0.0), float(box.content_h - 1))
    lx = round(cx / max(1, box.content_w - 1) * (monitor.logical_w - 1))
    ly = round(cy / max(1, box.content_h - 1) * (monitor.logical_h - 1))
    return LogicalPoint(x=monitor.x + lx, y=monitor.y + ly)


def logical_to_model(
    gx: float,
    gy: float,
    monitor: MonitorGeometry,
    box: LetterboxSpec,
) -> tuple[int, int] | None:
    """Convert global desktop cursor coordinates back into normalized `0..1000` coordinates.

    Returns `None` when the pointer is outside `monitor`.
    """
    lx = gx - monitor.x
    ly = gy - monitor.y
    if not (0 <= lx < monitor.logical_w and 0 <= ly < monitor.logical_h):
        return None
    cx = box.pad_x + lx / max(1, monitor.logical_w - 1) * (box.content_w - 1)
    cy = box.pad_y + ly / max(1, monitor.logical_h - 1) * (box.content_h - 1)
    mx = round(cx / max(1, box.canvas_w - 1) * COORD_MAX)
    my = round(cy / max(1, box.canvas_h - 1) * COORD_MAX)
    return mx, my


def _coord_offsets(name: str, arg_len: int) -> tuple[int, ...]:
    if name in _ONE_POINT_EVENTS and arg_len >= 2:
        return (0,)
    if name == "drag" and arg_len >= 4:
        return (0, 2)
    if name == "scroll" and arg_len >= 3:
        return (1,)
    return ()


def validate_step_coords(step: RilStep, box: LetterboxSpec) -> str | None:
    """Reject out-of-range coordinates instead of silently clamping them to screen edges."""
    del box
    if not isinstance(step, RilEvent):
        return None
    for idx in _coord_offsets(step.name, len(step.args)):
        xs, ys = step.args[idx], step.args[idx + 1]
        try:
            mx, my = float(xs), float(ys)
        except ValueError:
            continue
        if not (0 <= mx <= COORD_MAX and 0 <= my <= COORD_MAX):
            return (
                f"coordinates ({xs},{ys}) are out of screen bounds "
                f"(use normalized coordinates X in 0..{COORD_MAX}, Y in 0..{COORD_MAX})"
            )
    return None


def check_pointer_ready(step: RilStep, current_pointer: tuple[int, int] | None) -> str | None:
    """Reject coordinate-less pointer actions before the virtual cursor has been positioned."""
    if current_pointer is not None or not isinstance(step, RilEvent):
        return None
    if step.name not in _BARE_POINTER_ACTIONS:
        return None
    bare_scroll = step.name == "scroll" and len(step.args) == 1
    bare_other = step.name != "scroll" and not step.args
    if bare_scroll or bare_other:
        return f"{step.name}! needs X,Y coordinates before the agent cursor has moved"
    return None
