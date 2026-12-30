"""Action-aware cancellable settle delays and adaptive probe-only polling (Layer 2)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Protocol

from adapters.desktop.types import CapturedFrame
from core.types import HarnessConfig
from engine.pacer import PacingProfile, SettlePlan, cancellable_sleep
from engine.ports import DesktopPort


class _FrameLike(Protocol):
    @property
    def changed(self) -> bool: ...


def compute_settle_plan(reply: str, config: HarnessConfig) -> SettlePlan:
    """Build either a fixed sleep or an adaptive wait-for-change polling plan for `reply`."""
    return PacingProfile.from_config(config).plan_settle(None, reply)


__all__ = [
    "SettlePlan",
    "cancellable_sleep",
    "compute_settle_plan",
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
) -> CapturedFrame | None:
    """Settle a `DesktopPort` using probe-only hashing and a single cached BMP encode."""
    return await wait_for_settled_frame(
        desktop.capture,
        cancel_event,
        plan,
        probe_fn=lambda: desktop.capture(probe_only=True),
        encode_cached_fn=lambda: desktop.capture(encode_cached=True),
        clock_ms=clock_ms,
    )
