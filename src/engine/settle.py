"""Action-aware cancellable settle delays and adaptive probe-only polling (Layer 2)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Protocol

from adapters.desktop.types import CapturedFrame
from core.types import HarnessConfig, RilEvent
from engine.pacer import PacingProfile, SettlePlan, cancellable_sleep
from engine.ports import DesktopPort


class _FrameLike(Protocol):
    @property
    def changed(self) -> bool: ...


def compute_settle_plan(reply: str, config: HarnessConfig) -> SettlePlan:
    """Build either a fixed sleep or an adaptive wait-for-change polling plan for `reply`."""
    return PacingProfile.from_config(config).plan_settle(None, reply)


def adjust_plan_for_elapsed(plan: SettlePlan, elapsed_ms: float) -> SettlePlan:
    """Subtract time already spent draining SSE `[DONE]` from `initial_ms` and `max_wait_ms`."""
    spent = max(0, int(elapsed_ms))
    if spent <= 0:
        return plan
    return replace(
        plan,
        initial_ms=max(0, plan.initial_ms - spent),
        max_wait_ms=max(0, plan.max_wait_ms - spent),
    )


def _parse_int_pair(args: tuple[str, ...], start: int) -> tuple[int, int] | None:
    if len(args) < start + 2:
        return None
    try:
        return round(float(args[start])), round(float(args[start + 1]))
    except ValueError:
        return None


def extract_focus_point(
    last_event: RilEvent | None, pointer: tuple[int, int] | None
) -> tuple[int, int] | None:
    """Return the model-space `(x, y)` focal point of `last_event` for ROI dirty-patch probing."""
    if last_event is None:
        return None
    name = last_event.name
    if name in ("click", "right", "middle", "double", "triple", "move"):
        return _parse_int_pair(last_event.args, 0) or pointer
    if name == "scroll":
        return _parse_int_pair(last_event.args, 1) or pointer
    if name == "drag":
        return _parse_int_pair(last_event.args, 2) or pointer
    return None


FAST_EXIT_DIFF_PCT = 0.03


@dataclass(frozen=True, slots=True)
class ChangeFilter:
    """Noise-suppression thresholds for deciding whether a probed frame changed."""

    min_diff_pct: float = 0.03
    last_sent_pointer: tuple[int, int] | None = None
    focus_radius: int = 32
    on_frame_ready: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class _SettleRuntime[TFrame: _FrameLike]:
    probe_fn: Callable[[], TFrame]
    encode_cached_fn: Callable[[], TFrame] | None
    cancel_event: asyncio.Event
    plan: SettlePlan
    now: Callable[[], float]
    change_filter: ChangeFilter | None = None
    on_frame_ready: Callable[[str], None] | None = None


def cursor_did_move(
    prev_ptr: tuple[int, int] | None,
    curr_ptr: tuple[int, int] | None,
    *,
    tol: int = 2,
) -> bool:
    """Return True when pointer moved more than `tol` logical px since the last sent frame."""
    if prev_ptr is None or curr_ptr is None:
        return False
    return abs(prev_ptr[0] - curr_ptr[0]) > tol or abs(prev_ptr[1] - curr_ptr[1]) > tol


def is_significant_change(
    frame: object,
    *,
    min_diff_pct: float = 0.03,
    cursor_moved: bool = False,
) -> bool:
    """Return True when a frame represents a real change rather than background UI noise."""
    if not getattr(frame, "changed", False):
        return False
    if cursor_moved:
        return True
    roi = getattr(frame, "roi_changed", None)
    if roi is True:
        return True
    pct = getattr(frame, "changed_pct", None)
    if pct is None:
        return True
    if roi is False:
        return float(pct) >= min_diff_pct
    return True


def _frame_is_significant(frame: object, flt: ChangeFilter | None) -> bool:
    if flt is None:
        return bool(getattr(frame, "changed", False))
    moved = cursor_did_move(flt.last_sent_pointer, getattr(frame, "pointer", None))
    return is_significant_change(frame, min_diff_pct=flt.min_diff_pct, cursor_moved=moved)


def _as_unchanged[TFrame: _FrameLike](frame: TFrame) -> TFrame:
    if not frame.changed or not is_dataclass(frame) or isinstance(frame, type):
        return frame
    names = {f.name for f in fields(frame)}
    updates: dict[str, object] = {"changed": False}
    if "path" in names:
        updates["path"] = None
    if "thumb_path" in names:
        updates["thumb_path"] = None
    return replace(frame, **updates)


def _is_major_change(frame: object) -> bool:
    """Return True when tile diff meets `FAST_EXIT_DIFF_PCT` (popup, tab switch, video)."""
    pct = getattr(frame, "changed_pct", None)
    return isinstance(pct, (int, float)) and pct >= FAST_EXIT_DIFF_PCT


__all__ = [
    "FAST_EXIT_DIFF_PCT",
    "ChangeFilter",
    "SettlePlan",
    "adjust_plan_for_elapsed",
    "cancellable_sleep",
    "compute_settle_plan",
    "cursor_did_move",
    "extract_focus_point",
    "is_significant_change",
    "settle_desktop",
    "wait_for_settled_frame",
]


async def _finish_settled[TFrame: _FrameLike](
    frame: TFrame,
    rt: _SettleRuntime[TFrame],
) -> TFrame:
    if not frame.changed or rt.cancel_event.is_set():
        return frame
    encoded = (
        await asyncio.to_thread(rt.encode_cached_fn)
        if rt.encode_cached_fn is not None and not getattr(frame, "path", None)
        else frame
    )
    path = getattr(encoded, "path", None)
    if rt.on_frame_ready is not None and isinstance(path, str) and path:
        rt.on_frame_ready(path)
    return encoded


async def _debounce_frame[TFrame: _FrameLike](frame: TFrame, rt: _SettleRuntime[TFrame]) -> TFrame:
    await cancellable_sleep(rt.cancel_event, rt.plan.debounce_ms)
    if rt.cancel_event.is_set():
        return frame
    latest = await asyncio.to_thread(rt.probe_fn)
    return latest if _frame_is_significant(latest, rt.change_filter) else frame


async def _settle_with_early_encode[TFrame: _FrameLike](
    frame: TFrame, rt: _SettleRuntime[TFrame]
) -> TFrame:
    early = await _finish_settled(frame, rt)
    await cancellable_sleep(rt.cancel_event, rt.plan.debounce_ms)
    if rt.cancel_event.is_set():
        return early
    latest = await asyncio.to_thread(rt.probe_fn)
    if _frame_is_significant(latest, rt.change_filter):
        return await _finish_settled(latest, rt)
    return early


async def _poll_first_change[TFrame: _FrameLike](rt: _SettleRuntime[TFrame]) -> TFrame | None:
    deadline = rt.now() + rt.plan.max_wait_ms
    await cancellable_sleep(rt.cancel_event, rt.plan.initial_ms)
    while not rt.cancel_event.is_set():
        frame = await asyncio.to_thread(rt.probe_fn)
        if _frame_is_significant(frame, rt.change_filter):
            if _is_major_change(frame) or rt.plan.debounce_ms <= 0:
                return await _finish_settled(frame, rt)
            if rt.on_frame_ready is not None:
                return await _settle_with_early_encode(frame, rt)
            return await _finish_settled(await _debounce_frame(frame, rt), rt)
        remaining = int(deadline - rt.now())
        if remaining <= 0:
            return _as_unchanged(frame)
        await cancellable_sleep(rt.cancel_event, min(rt.plan.poll_ms, remaining))
    return None


async def _finish_stabilized[TFrame: _FrameLike](
    last_changed: TFrame,
    early: TFrame | None,
    rt: _SettleRuntime[TFrame],
) -> TFrame:
    if early is not None and last_changed is early:
        return early
    return await _finish_settled(last_changed, rt)


async def _poll_stabilize[TFrame: _FrameLike](rt: _SettleRuntime[TFrame]) -> TFrame | None:
    deadline = rt.now() + rt.plan.max_wait_ms
    await cancellable_sleep(rt.cancel_event, rt.plan.initial_ms)
    last_changed: TFrame | None = None
    early: TFrame | None = None
    while not rt.cancel_event.is_set():
        frame = await asyncio.to_thread(rt.probe_fn)
        if _frame_is_significant(frame, rt.change_filter):
            if early is None and rt.on_frame_ready is not None:
                early = await _finish_settled(frame, rt)
                last_changed = early
            else:
                last_changed = frame
        elif last_changed is not None:
            return await _finish_stabilized(last_changed, early, rt)
        else:
            return _as_unchanged(frame)
        remaining = int(deadline - rt.now())
        if remaining <= 0:
            if early is not None:
                return early
            if last_changed is not None:
                return await _finish_stabilized(last_changed, early, rt)
            return _as_unchanged(frame)
        await cancellable_sleep(rt.cancel_event, min(rt.plan.poll_ms, remaining))
    return None


async def _run_settle[TFrame: _FrameLike](rt: _SettleRuntime[TFrame]) -> TFrame | None:
    if rt.plan.max_wait_ms <= 0 or rt.cancel_event.is_set():
        return None
    if rt.plan.poll_ms <= 0 or rt.plan.mode == "fixed":
        await cancellable_sleep(rt.cancel_event, rt.plan.initial_ms)
        return None
    if rt.plan.mode == "stabilize":
        return await _poll_stabilize(rt)
    return await _poll_first_change(rt)


async def wait_for_settled_frame[TFrame: _FrameLike](
    capture_fn: Callable[[], TFrame],
    cancel_event: asyncio.Event,
    plan: SettlePlan,
    *,
    probe_fn: Callable[[], TFrame] | None = None,
    encode_cached_fn: Callable[[], TFrame] | None = None,
    clock_ms: Callable[[], float] | None = None,
) -> TFrame | None:
    """Wait per `plan`; poll via `probe_fn` and encode at most once via `encode_cached_fn`."""
    now = clock_ms or (lambda: time.perf_counter() * 1000.0)
    poller = probe_fn if probe_fn is not None else capture_fn
    return await _run_settle(_SettleRuntime(poller, encode_cached_fn, cancel_event, plan, now))


async def settle_desktop(
    desktop: DesktopPort,
    cancel_event: asyncio.Event,
    plan: SettlePlan,
    *,
    clock_ms: Callable[[], float] | None = None,
    focus: tuple[int, int] | None = None,
    change_filter: ChangeFilter | None = None,
) -> CapturedFrame | None:
    """Settle a `DesktopPort` using probe-only hashing (with ROI noise filter) and cached encode."""
    now = clock_ms or (lambda: time.perf_counter() * 1000.0)
    radius = change_filter.focus_radius if change_filter is not None else 32
    ready_cb = change_filter.on_frame_ready if change_filter is not None else None
    rt = _SettleRuntime(
        probe_fn=lambda: desktop.capture(probe_only=True, focus=focus, focus_radius=radius),
        encode_cached_fn=lambda: desktop.capture(encode_cached=True),
        cancel_event=cancel_event,
        plan=plan,
        now=now,
        change_filter=change_filter,
        on_frame_ready=ready_cb,
    )
    return await _run_settle(rt)
