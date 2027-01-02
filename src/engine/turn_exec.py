"""Async streaming RIL step execution helper with chain focus-gate support (Layer 2)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

import engine.turn_prep as tp
from core.trace import TurnTrace, mono_ns
from core.types import HarnessConfig, LetterboxSpec, RilEvent, RilStep
from engine.chain_gate import ChainGateDeps, wait_chain_gate
from engine.hud_emit import TurnHudTracker
from engine.input_guard import BridgeInputGuard
from engine.pacer import ActionPacer
from engine.ports import DesktopPort, StreamState, record_exec_telemetry


@dataclass(slots=True)
class ChunkExecEnv:
    """Mutable runtime dependencies needed while executing streamed RIL steps in one turn."""

    desktop: DesktopPort
    input_guard: BridgeInputGuard
    pacer: ActionPacer
    cancel_event: asyncio.Event
    box: LetterboxSpec
    pointer: tuple[int, int] | None
    frame_changed: bool
    clock_ms: Callable[[], float]
    config: HarnessConfig
    step_idx: int = 0
    prev_step: RilStep | None = None


async def _pace_or_gate(env: ChunkExecEnv, step: RilStep, trace: TurnTrace) -> str | None:
    if env.step_idx == 0 or env.prev_step is None:
        await env.pacer.pace_before_execute(step, env.cancel_event, frame_changed=env.frame_changed)
        return None
    deps = ChainGateDeps(
        desktop=env.desktop,
        guard=env.input_guard,
        cancel_event=env.cancel_event,
        config=env.config,
        clock_ms=env.clock_ms,
    )
    return await wait_chain_gate(
        deps,
        env.prev_step,
        step,
        step_idx=env.step_idx,
        pointer=env.pointer,
        trace=trace,
    )


async def execute_single_step(
    env: ChunkExecEnv,
    step: RilStep,
    raw_chunk: str,
    st: StreamState,
    trace: TurnTrace,
    hud: TurnHudTracker,
) -> str | None:
    """Validate, gate, execute, and record one parsed RIL step; return error string or `None`."""
    if st.error is not None or env.cancel_event.is_set():
        return st.error
    if isinstance(step, RilEvent) and step.name == "note":
        st.note = step.args[0][:160].strip() if step.args else st.note
        return None
    problem = tp.validate_runtime_step(step, env.box, env.pointer)
    if problem is not None:
        return problem
    trace.marks.setdefault("action_parsed", mono_ns())
    env.pointer = hud.on_step(step, raw_chunk, env.pointer, env.box)
    gate_err = await _pace_or_gate(env, step, trace)
    if gate_err is not None:
        st.chain_aborted = True
        return gate_err
    if env.cancel_event.is_set():
        return st.error
    record_exec_telemetry(await env.input_guard.run(env.desktop.execute, step), trace, st)
    st.action_done_ms = env.clock_ms()
    st.last_step = step
    env.pacer.record_step(step)
    env.step_idx += 1
    env.prev_step = step
    if isinstance(step, RilEvent):
        st.last_event = step
        env.input_guard.observe_event(step)
    return None
