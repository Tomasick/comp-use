"""Inter-step focus-gate probing and chain-abort safety for bounded RIL chains (Layer 2)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent, RilStep, RilText
from engine.input_guard import BridgeInputGuard
from engine.pacer import cancellable_sleep
from engine.ports import DesktopPort
from engine.settle import extract_focus_point, is_significant_change

type ChainGateMode = Literal["none", "direct", "soft_focus", "strict_opener"]
_OPENER_MODS = frozenset({"super", "meta", "win"})
_OPENER_COMBOS = frozenset({("ctrl", "t"), ("alt", "tab")})
_FOCUS_EVENTS = frozenset({"click", "right", "middle"})


@dataclass(frozen=True, slots=True)
class ChainGatePlan:
    """Timing and abort policy between two consecutive steps inside one RIL chain."""

    mode: ChainGateMode
    initial_ms: int
    max_wait_ms: int
    poll_ms: int
    abort_on_no_change: bool


@dataclass(frozen=True, slots=True)
class ChainGateDeps:
    """Runtime dependencies required while waiting for an inter-step UI focus gate."""

    desktop: DesktopPort
    guard: BridgeInputGuard
    cancel_event: asyncio.Event
    config: HarnessConfig
    clock_ms: Callable[[], float]


def _format_step(step: RilStep) -> str:
    if isinstance(step, RilText):
        return f'type!"{step.text[:24]}"'
    if isinstance(step, RilEvent):
        args = ",".join(step.args)
        return f"{step.name}!{args}" if args else f"{step.name}!"
    return step.raw[:24]


def _is_strict_opener(step: RilEvent) -> bool:
    if step.name == "double":
        return True
    if step.name != "key":
        return False
    lowered = tuple(k.lower() for k in step.args)
    return any(mod in lowered for mod in _OPENER_MODS) or lowered in _OPENER_COMBOS


def _is_focus_setter(step: RilEvent) -> bool:
    if step.name in _FOCUS_EVENTS:
        return True
    if step.name != "key":
        return False
    return tuple(k.lower() for k in step.args) == ("ctrl", "l")


def classify_chain_gate(
    prev_step: RilStep, next_step: RilStep, config: HarnessConfig
) -> ChainGatePlan:
    """Classify the synchronization gate required between `prev_step` and `next_step`."""
    if config.settle_ms <= 0:
        return ChainGatePlan("none", 0, 0, 0, False)
    if isinstance(prev_step, RilEvent) and _is_strict_opener(prev_step):
        max_ms = max(0, config.chain_opener_gate_ms)
        return ChainGatePlan("strict_opener", min(30, max_ms), max_ms, 20, True)
    if isinstance(prev_step, RilEvent) and _is_focus_setter(prev_step):
        max_ms = max(0, config.chain_focus_gate_ms)
        abort = prev_step.name == "click" and isinstance(next_step, RilText)
        return ChainGatePlan("soft_focus", min(30, max_ms), max_ms, 20, abort)
    gap = max(0, config.chain_step_gap_ms)
    return ChainGatePlan("direct", gap, gap, 0, False)


async def _probe_until_change(
    deps: ChainGateDeps,
    plan: ChainGatePlan,
    focus: tuple[int, int] | None,
) -> bool:
    deadline = deps.clock_ms() + plan.max_wait_ms
    await cancellable_sleep(deps.cancel_event, plan.initial_ms)
    while not deps.cancel_event.is_set():
        frame = await deps.guard.run(
            deps.desktop.capture,
            probe_only=True,
            focus=focus,
            focus_radius=deps.config.focus_radius,
        )
        if is_significant_change(
            frame, min_diff_pct=deps.config.min_frame_diff_pct, cursor_moved=False
        ):
            return True
        remaining = int(deadline - deps.clock_ms())
        if remaining <= 0:
            return False
        await cancellable_sleep(deps.cancel_event, min(plan.poll_ms, remaining))
    return True


async def wait_chain_gate(
    deps: ChainGateDeps,
    prev_step: RilStep,
    next_step: RilStep,
    *,
    step_idx: int,
    pointer: tuple[int, int] | None,
    trace: TurnTrace,
) -> str | None:
    """Wait for the UI gate between chained steps; return abort error message or `None`."""
    plan = classify_chain_gate(prev_step, next_step, deps.config)
    if plan.mode == "none":
        return None
    if plan.mode == "direct":
        await cancellable_sleep(deps.cancel_event, plan.initial_ms)
        return None
    focus = extract_focus_point(prev_step if isinstance(prev_step, RilEvent) else None, pointer)
    with trace.span("chain_gate"):
        changed = await _probe_until_change(deps, plan, focus)
    if changed or deps.cancel_event.is_set() or not plan.abort_on_no_change:
        return None
    return f"chain aborted after step {step_idx} ({_format_step(prev_step)}): no UI change"
