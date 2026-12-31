"""Async streaming RIL step execution helper extracted from `AgentSession` (Layer 2)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

import engine.turn_prep as tp
from core.ril_reader import RilReader
from core.trace import TurnTrace, mono_ns
from core.types import LetterboxSpec, RilEvent
from engine.hud_emit import TurnHudTracker
from engine.input_guard import BridgeInputGuard
from engine.pacer import ActionPacer
from engine.ports import DesktopPort, StreamState, record_exec_telemetry


@dataclass(slots=True)
class ChunkExecEnv:
    """Mutable runtime dependencies needed while executing one streamed RIL chunk."""

    desktop: DesktopPort
    input_guard: BridgeInputGuard
    pacer: ActionPacer
    cancel_event: asyncio.Event
    box: LetterboxSpec
    pointer: tuple[int, int] | None
    frame_changed: bool
    clock_ms: Callable[[], float]


async def execute_ril_chunk(
    env: ChunkExecEnv,
    reader: RilReader,
    chunk: str,
    st: StreamState,
    trace: TurnTrace,
    hud: TurnHudTracker,
) -> str | None:
    """Parse and execute every complete RIL step in `chunk` while updating `env.pointer`."""
    if st.error is not None or env.cancel_event.is_set():
        return st.error
    for step in reader.feed(chunk):
        if env.cancel_event.is_set():
            return st.error
        if isinstance(step, RilEvent) and step.name == "note":
            st.note = step.args[0][:160].strip() if step.args else st.note
            continue
        problem = tp.validate_runtime_step(step, env.box, env.pointer)
        if problem is not None:
            return problem
        trace.marks.setdefault("action_parsed", mono_ns())
        env.pointer = hud.on_step(step, chunk, env.pointer, env.box)
        await env.pacer.pace_before_execute(step, env.cancel_event, frame_changed=env.frame_changed)
        if env.cancel_event.is_set():
            return st.error
        record_exec_telemetry(await env.input_guard.run(env.desktop.execute, step), trace, st)
        st.action_done_ms = env.clock_ms()
        env.pacer.record_step(step)
        if isinstance(step, RilEvent):
            st.last_event = step
            env.input_guard.observe_event(step)
    return None
