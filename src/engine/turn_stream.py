"""Producer/consumer SSE streaming with chained execution and early settle overlap (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import engine.turn_prep as tp
from adapters.basalt_proto import BasaltRequestOptions
from adapters.desktop.types import CapturedFrame
from core.ril_reader import RilReader
from core.trace import TurnTrace
from core.types import RilEvent, RilStep
from engine.hud_emit import TurnHudTracker
from engine.ports import InferencePort, SessionHooks, StreamState, TurnMetrics
from engine.preencode import SettleRequest, settle_next_frame
from engine.turn_exec import ChunkExecEnv, execute_single_step

_TERMINAL_EVENTS = frozenset({"done", "fail", "answer"})


@dataclass(frozen=True, slots=True)
class _ActionsDone:
    reply: str


@dataclass(frozen=True, slots=True)
class _StreamEOF:
    pass


type _QueueItem = tuple[RilStep, str] | _ActionsDone | _StreamEOF


@dataclass(frozen=True, slots=True)
class TurnStreamDeps:
    """Dependencies required to stream and execute one model turn."""

    inference: InferencePort
    env: ChunkExecEnv
    hooks: SessionHooks
    turn_counter: int
    last_sent_pointer: tuple[int, int] | None
    on_frame_ready: Callable[[str], None] | None = None


@dataclass(slots=True)
class TurnStreamResult:
    """Output of `stream_and_execute_turn()`, including any early background settle task."""

    reply: str
    metrics: TurnMetrics
    state: StreamState
    bg_settle: asyncio.Task[CapturedFrame | None] | None = None


@dataclass(slots=True)
class _ProducerState:
    stream: Any
    queue: asyncio.Queue[_QueueItem]
    st: StreamState
    hud: TurnHudTracker
    deps: TurnStreamDeps
    deadline: float | None
    t0: float


def _can_start_bg_settle(env: ChunkExecEnv, st: StreamState) -> bool:
    if st.error is not None or env.cancel_event.is_set() or env.config.settle_ms <= 0:
        return False
    if st.last_step is None:
        return False
    return not (st.last_event is not None and st.last_event.name in _TERMINAL_EVENTS)


def _spawn_bg_settle(
    deps: TurnStreamDeps, st: StreamState, reply: str
) -> asyncio.Task[CapturedFrame | None]:
    env = deps.env
    req = SettleRequest(
        reply=reply,
        last_ev=st.last_event,
        spent_ms=0.0,
        last_sent_pointer=deps.last_sent_pointer,
        current_pointer=env.pointer,
        on_frame_ready=deps.on_frame_ready,
        last_step=st.last_step,
    )
    return asyncio.create_task(
        settle_next_frame(env.desktop, env.cancel_event, env.pacer, env.config, req, env.clock_ms)
    )


async def _consume_steps(
    deps: TurnStreamDeps,
    queue: asyncio.Queue[_QueueItem],
    st: StreamState,
    trace: TurnTrace,
    hud: TurnHudTracker,
) -> asyncio.Task[CapturedFrame | None] | None:
    bg_settle: asyncio.Task[CapturedFrame | None] | None = None
    while True:
        item = await queue.get()
        if isinstance(item, _StreamEOF):
            return bg_settle
        if isinstance(item, _ActionsDone):
            if bg_settle is None and _can_start_bg_settle(deps.env, st):
                bg_settle = _spawn_bg_settle(deps, st, item.reply)
            continue
        step, chunk = item
        if st.error is not None or deps.env.cancel_event.is_set():
            continue
        err = await execute_single_step(deps.env, step, chunk, st, trace, hud)
        if err is not None:
            st.error = err


def cancel_task_now(task: asyncio.Task[Any] | None) -> None:
    """Request non-blocking cancellation for an optional background task."""
    if task is not None and not task.done():
        task.cancel()


async def cancel_task(task: asyncio.Task[Any] | None) -> None:
    """Cancel an optional background task and await its clean termination."""
    if task is None or task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def resolve_next_prefetched_frame(
    bg_settle: asyncio.Task[CapturedFrame | None] | None,
    chain_aborted: bool,
    deps: TurnStreamDeps,
    last_info: tuple[str, RilEvent | None, RilStep | None, float | None],
) -> CapturedFrame | None:
    """Await an early background settle task, skip after chain-abort, or run fallback settle."""
    if bg_settle is not None:
        with contextlib.suppress(asyncio.CancelledError):
            return await bg_settle
        return None
    if chain_aborted:
        return None
    reply, last_ev, last_step, done_ms = last_info
    env = deps.env
    spent = 0.0 if done_ms is None else env.clock_ms() - done_ms
    req = SettleRequest(
        reply, last_ev, spent, deps.last_sent_pointer, env.pointer, deps.on_frame_ready, last_step
    )
    return await settle_next_frame(
        env.desktop, env.cancel_event, env.pacer, env.config, req, env.clock_ms
    )


def _enqueue_chunk_steps(
    ps: _ProducerState, reader: RilReader, chunk: str, actions_done_sent: bool
) -> bool:
    for step in reader.feed(chunk):
        ps.queue.put_nowait((step, chunk))
        if not actions_done_sent and isinstance(step, RilEvent) and step.name == "note":
            ps.queue.put_nowait(_ActionsDone(ps.st.normalized))
            actions_done_sent = True
    return actions_done_sent


async def _produce_sse(ps: _ProducerState) -> None:
    reader, actions_done_sent = RilReader(), False
    try:
        while (
            delta := await tp.next_delta_or_cancel(ps.stream, ps.deps.env.cancel_event, ps.deadline)
        ) is not None:
            elapsed_ms = ps.deps.env.clock_ms() - ps.t0
            chunk, aborted, closed = tp.advance_stream_chunk_ext(
                ps.st, delta, elapsed_ms, ps.deps.env.config
            )
            ps.hud.on_delta(delta, ps.st.raw_text)
            if aborted:
                break
            if chunk is not None:
                actions_done_sent = _enqueue_chunk_steps(ps, reader, chunk, actions_done_sent)
            if closed and not actions_done_sent:
                ps.queue.put_nowait(_ActionsDone(ps.st.normalized))
                actions_done_sent = True
    finally:
        await tp.close_async_stream(ps.stream)
        ps.queue.put_nowait(_StreamEOF())


async def stream_and_execute_turn(
    deps: TurnStreamDeps,
    msgs: list[dict[str, Any]],
    opts: BasaltRequestOptions,
    t0: float,
    trace: TurnTrace,
    *,
    timeout_s: float | None = None,
) -> TurnStreamResult:
    """Stream SSE deltas while executing parsed RIL steps concurrently on an `asyncio.Queue`."""
    st = StreamState(executed_steps=[])
    hud = TurnHudTracker(deps.hooks, deps.turn_counter, lang=deps.env.config.language)
    queue: asyncio.Queue[_QueueItem] = asyncio.Queue()
    dl = asyncio.get_running_loop().time() + timeout_s if timeout_s is not None else None
    stream = deps.inference.stream_chat(
        msgs, opts, cancel_event=deps.env.cancel_event, trace=trace, timeout_s=timeout_s
    ).__aiter__()
    consumer = asyncio.create_task(_consume_steps(deps, queue, st, trace, hud))
    ps = _ProducerState(stream, queue, st, hud, deps, dl, t0)
    try:
        await _produce_sse(ps)
        bg_settle = await consumer
    except BaseException:
        await cancel_task(consumer)
        if consumer.done() and not consumer.cancelled():
            with contextlib.suppress(Exception):
                await cancel_task(consumer.result())
        raise
    st.normalized = st.normalized or st.raw_text.strip()
    metrics = st.to_metrics(deps.turn_counter, deps.env.clock_ms() - t0)
    return TurnStreamResult(st.normalized, metrics, st, bg_settle)
