"""Action-aware cancellable settle delays and adaptive probe-only polling (Layer 2)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace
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


def _is_major_change(frame: object) -> bool:
    """Return True when tile diff meets `FAST_EXIT_DIFF_PCT` (popup, tab switch, video)."""
    pct = getattr(frame, "changed_pct", None)
    return isinstance(pct, (int, float)) and pct >= FAST_EXIT_DIFF_PCT


__all__ = [
    "FAST_EXIT_DIFF_PCT",
    "SettlePlan",
    "adjust_plan_for_elapsed",
    "cancellable_sleep",
    "compute_settle_plan",
    "extract_focus_point",
    "settle_desktop",
    "wait_for_settled_frame",
]


async def _finish_settled[TFrame: _FrameLike](
    frame: TFrame,
    encode_cached_fn: Callable[[], TFrame] | None,
    cancel_event: asyncio.Event,
) -> TFrame:
    if encode_cached_fn is None or not frame.changed or cancel_event.is_set():
        return frame
    return await asyncio.to_thread(encode_cached_fn)


async def _debounce_frame[TFrame: _FrameLike](
    frame: TFrame,
    probe_fn: Callable[[], TFrame],
    cancel_event: asyncio.Event,
    debounce_ms: int,
) -> TFrame:
    if debounce_ms <= 0:
        return frame
    await cancellable_sleep(cancel_event, debounce_ms)
    if cancel_event.is_set():
        return frame
    latest = await asyncio.to_thread(probe_fn)
    return latest if latest.changed else frame


async def _poll_first_change[TFrame: _FrameLike](
    probe_fn: Callable[[], TFrame],
    encode_cached_fn: Callable[[], TFrame] | None,
    cancel_event: asyncio.Event,
    plan: SettlePlan,
    now: Callable[[], float],
) -> TFrame | None:
    deadline = now() + plan.max_wait_ms
    await cancellable_sleep(cancel_event, plan.initial_ms)
    while not cancel_event.is_set():
        frame = await asyncio.to_thread(probe_fn)
        if frame.changed:
            if _is_major_change(frame):
                return await _finish_settled(frame, encode_cached_fn, cancel_event)
            settled = await _debounce_frame(frame, probe_fn, cancel_event, plan.debounce_ms)
            return await _finish_settled(settled, encode_cached_fn, cancel_event)
        remaining = int(deadline - now())
        if remaining <= 0:
            return frame
        await cancellable_sleep(cancel_event, min(plan.poll_ms, remaining))
    return None


async def _poll_stabilize[TFrame: _FrameLike](
    probe_fn: Callable[[], TFrame],
    encode_cached_fn: Callable[[], TFrame] | None,
    cancel_event: asyncio.Event,
    plan: SettlePlan,
    now: Callable[[], float],
) -> TFrame | None:
    deadline = now() + plan.max_wait_ms
    await cancellable_sleep(cancel_event, plan.initial_ms)
    last_changed: TFrame | None = None
    while not cancel_event.is_set():
        frame = await asyncio.to_thread(probe_fn)
        if frame.changed:
            last_changed = frame
        elif last_changed is not None:
            return await _finish_settled(last_changed, encode_cached_fn, cancel_event)
        else:
            return frame
        remaining = int(deadline - now())
        if remaining <= 0:
            if last_changed is not None:
                return await _finish_settled(last_changed, encode_cached_fn, cancel_event)
            return frame
        await cancellable_sleep(cancel_event, min(plan.poll_ms, remaining))
    return None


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
    if plan.max_wait_ms <= 0 or cancel_event.is_set():
        return None
    if plan.poll_ms <= 0 or plan.mode == "fixed":
        await cancellable_sleep(cancel_event, plan.initial_ms)
        return None
    now = clock_ms or (lambda: time.perf_counter() * 1000.0)
    poller = probe_fn if probe_fn is not None else capture_fn
    if plan.mode == "stabilize":
        return await _poll_stabilize(poller, encode_cached_fn, cancel_event, plan, now)
    return await _poll_first_change(poller, encode_cached_fn, cancel_event, plan, now)


async def settle_desktop(
    desktop: DesktopPort,
    cancel_event: asyncio.Event,
    plan: SettlePlan,
    *,
    clock_ms: Callable[[], float] | None = None,
    focus: tuple[int, int] | None = None,
) -> CapturedFrame | None:
    """Settle a `DesktopPort` using probe-only hashing (with optional ROI) and cached encode."""
    return await wait_for_settled_frame(
        desktop.capture,
        cancel_event,
        plan,
        probe_fn=lambda: desktop.capture(probe_only=True, focus=focus),
        encode_cached_fn=lambda: desktop.capture(encode_cached=True),
        clock_ms=clock_ms,
    )
