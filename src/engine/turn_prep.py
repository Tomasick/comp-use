"""Pure stamp-formatting and turn-completion helpers for `AgentSession` (Layer 2)."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame
from core.coords import check_pointer_ready, validate_step_coords
from core.loop_filter import detect_repetition_loop, sanitize_loop_reply
from core.ril_program import classify_closing, extract_ending, extract_program
from core.ril_reader import validate_step
from core.ril_sanitize import sanitize_typed_reply
from core.types import HarnessConfig, LetterboxSpec, RilEvent, RilStep
from engine.history_models import SCREEN_UNCHANGED_MARKER, HistoryTurn
from engine.input_guard import BridgeInputGuard
from engine.ports import DesktopPort, StreamState, TurnMetrics
from engine.reasoning import compute_max_tokens, prepare_turn_reasoning


def validate_runtime_step(
    step: RilStep, box: LetterboxSpec, pointer: tuple[int, int] | None
) -> str | None:
    """Validate syntax, normalized bounds, and pointer readiness for one parsed step."""
    return (
        validate_step(step) or validate_step_coords(step, box) or check_pointer_ready(step, pointer)
    )


def record_stream_delta(st: StreamState, delta: BasaltDelta, ttft_elapsed_ms: float) -> None:
    """Accumulate timing, usage, reasoning, and raw text from one SSE delta."""
    if st.ttft_ms is None and (delta.text or delta.reasoning):
        st.ttft_ms = ttft_elapsed_ms
    st.record_usage(delta)
    if delta.reasoning:
        st.reasoning += delta.reasoning
    if delta.text:
        st.raw_text += delta.text


@dataclass(frozen=True, slots=True)
class StampState:
    """Snapshot of session state included in a frame's textual stamp."""

    now_ms: float
    last_action_ms: float | None
    held: list[str]
    last_error: str | None
    goal_reminder: str | None = None


def build_turn_stamp(frame: CapturedFrame, state: StampState) -> str:
    """Build the compact per-frame metadata stamp sent alongside the screenshot."""
    parts: list[str] = []
    if state.last_action_ms is not None:
        age_s = max(0.0, (state.now_ms - state.last_action_ms) / 1000.0)
        parts.append(f"dt={age_s:.2f}s")
    if state.held:
        parts.append(f"held={','.join(state.held)}")
    if state.last_error:
        parts.append(f"err={state.last_error}")
    if not frame.changed:
        parts.append(SCREEN_UNCHANGED_MARKER)
    if frame.pointer is not None:
        parts.append(f"ptr={frame.pointer[0]},{frame.pointer[1]}")
    if state.goal_reminder:
        parts.append(f'goal="{state.goal_reminder}"')
    return " ".join(parts)


def resolve_completion(
    reply: str,
    last_ev: RilEvent | None,
    *,
    use_grammar: bool,
    prose_streak: int,
) -> tuple[tuple[str, str] | None, int]:
    """Determine whether a turn ends the task and return `(outcome, next_prose_streak)`."""
    if last_ev is not None and last_ev.name in ("done", "fail", "answer"):
        return (last_ev.name, (last_ev.args[0] if last_ev.args else "")), 0
    if (ending := extract_ending(reply) if last_ev is None else None) is not None:
        return ending, 0
    if use_grammar:
        return None, prose_streak
    kind = classify_closing(reply)
    if kind == "done":
        return ("done", reply), 0
    next_streak = prose_streak + 1 if kind == "sentence" else 0
    if next_streak >= 2:
        return ("done", reply), 0
    return None, next_streak


def build_request_options(config: HarnessConfig, grammar: str | None) -> BasaltRequestOptions:
    """Build Basalt request options matching the active harness config."""
    thinking = config.effort != "off"
    return BasaltRequestOptions(
        max_tokens=compute_max_tokens(config.effort, config.reasoning_budget_tokens),
        temperature=config.temperature,
        effort=config.effort,
        grammar=grammar,
        reasoning_budget_tokens=config.reasoning_budget_tokens if thinking else None,
        thinking_temperature=config.thinking_temperature if thinking else None,
        frequency_penalty=config.frequency_penalty,
        presence_penalty=config.presence_penalty,
        repetition_penalty=config.repetition_penalty,
        penalty_last_n=config.penalty_last_n,
    )


def maybe_abort_loop(st: StreamState) -> bool:
    """Detect a trailing repetition loop mid-stream, sanitize `st`, and report abort."""
    if st.error is not None or detect_repetition_loop(st.raw_text) is None:
        return False
    st.normalized, st.error = sanitize_loop_reply(st.raw_text)
    return True


def finalize_reply(reply: str, st: StreamState, metrics: TurnMetrics) -> tuple[str, TurnMetrics]:
    """Sanitize a completed turn reply for repetition loops and leaked RIL suffixes."""
    if st.error is not None:
        clean_typed, stripped = sanitize_typed_reply(reply)
        if stripped is not None:
            return clean_typed, replace(metrics, action_text=clean_typed)
        return reply, metrics
    clean, loop_err = sanitize_loop_reply(reply, finish_reason=metrics.finish_reason)
    if loop_err is not None:
        return clean, replace(metrics, action_text=clean, error=loop_err)
    clean_typed, stripped = sanitize_typed_reply(reply)
    if stripped is not None:
        return clean_typed, replace(metrics, action_text=clean_typed)
    return reply, metrics


@dataclass(frozen=True, slots=True)
class TurnMeta:
    """Metadata attached to a committed `HistoryTurn`."""

    pending_text: str
    stamp: str
    interrupted: bool = False
    task_id: int | None = None


def build_history_turn(
    frame: CapturedFrame,
    st: StreamState,
    metrics: TurnMetrics,
    meta: TurnMeta,
) -> HistoryTurn:
    """Construct a `HistoryTurn` preserving reasoning, note, timestamp, error, and task ID."""
    img = frame.path if frame.changed else None
    thumb = frame.thumb_path if frame.changed else None
    cr, rt = prepare_turn_reasoning(st.reasoning, st.reasoning_tokens)
    return HistoryTurn(
        img,
        meta.pending_text,
        meta.stamp,
        metrics.action_text,
        frame.image_tokens,
        False,
        cr,
        rt,
        timestamp_hhmm=time.strftime("%H:%M"),
        interrupted=meta.interrupted,
        note=st.note,
        error=metrics.error,
        task_id=meta.task_id,
        thumb_path=thumb,
        thumb_tokens=frame.thumb_tokens,
        image_tier="full",
    )


async def next_delta_or_cancel(
    stream: AsyncIterator[BasaltDelta],
    cancel_event: asyncio.Event,
    deadline: float | None,
) -> BasaltDelta | None:
    """Advance `stream`, returning `None` on EOF/cancel or raising `TimeoutError`."""
    if cancel_event.is_set():
        return None
    remaining = deadline - asyncio.get_running_loop().time() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        raise TimeoutError("task timed out")

    async def _next() -> BasaltDelta:
        return await stream.__anext__()

    step = asyncio.create_task(_next())
    waiter = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {step, waiter}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
        )
        for p in pending:
            p.cancel()
        if step in done:
            await asyncio.gather(waiter, return_exceptions=True)
            try:
                return step.result()
            except StopAsyncIteration:
                return None
        await asyncio.gather(step, return_exceptions=True)
        if waiter in done:
            return None
        raise TimeoutError("task timed out")
    except BaseException:
        step.cancel()
        waiter.cancel()
        await asyncio.gather(step, waiter, return_exceptions=True)
        raise


def effective_need_full(need_full: bool, live_images: int) -> bool:
    """Force a full screenshot whenever history holds zero live full-res images."""
    return need_full or live_images <= 0


def can_reuse_prefetched(prefetched: CapturedFrame | None, need_full: bool) -> bool:
    """Return True when a settled prefetched frame can be reused for the next turn."""
    if prefetched is None:
        return False
    if prefetched.changed:
        return prefetched.path is not None
    return not need_full


async def capture_turn_frame(
    desktop: DesktopPort,
    guard: BridgeInputGuard,
    prefetched: CapturedFrame | None,
    need_full: bool,
) -> tuple[CapturedFrame, bool]:
    """Select a valid prefetched frame or capture a fresh one; return `(frame, next_need_full)`."""
    if can_reuse_prefetched(prefetched, need_full) and prefetched is not None:
        frame = prefetched
    else:
        frame = await guard.run(desktop.capture, force=need_full)
    if frame.changed and frame.path is None:
        frame = await guard.run(desktop.capture, force=True)
    return frame, True if frame.changed else need_full


def advance_stream_chunk_ext(
    st: StreamState, delta: BasaltDelta, elapsed_ms: float, config: HarnessConfig
) -> tuple[str | None, bool, bool]:
    """Update `st` for one delta; return `(new_chunk_or_none, aborted_for_loop, closed)`."""
    record_stream_delta(st, delta, elapsed_ms)
    if not st.raw_text or (not delta.text and not delta.finished):
        return None, False, False
    if delta.text and maybe_abort_loop(st):
        return None, True, False
    st.normalized, closed = extract_program(
        st.raw_text,
        delta.finished,
        single_event=config.effective_max_chain_steps <= 1,
        strict_grammar=config.use_grammar,
    )
    if len(st.normalized) <= st.consumed:
        return None, False, closed
    chunk, st.consumed = st.normalized[st.consumed :], len(st.normalized)
    return chunk, False, closed


def advance_stream_chunk(
    st: StreamState, delta: BasaltDelta, elapsed_ms: float, config: HarnessConfig
) -> tuple[str | None, bool]:
    """Update `st` for one delta; return `(new_chunk_or_none, aborted_for_loop)`."""
    chunk, aborted, _closed = advance_stream_chunk_ext(st, delta, elapsed_ms, config)
    return chunk, aborted


async def close_async_stream(stream: object) -> None:
    """Close an async iterator/generator cleanly if it exposes `aclose()`."""
    aclose = getattr(stream, "aclose", None)
    if callable(aclose):
        res = aclose()
        if inspect.isawaitable(res):
            await res


def compact_turn_history(
    frame: CapturedFrame, pending_text: str, stamp: str, history: Any
) -> tuple[str | None, int]:
    """Compact conversation history for the incoming frame; return `(image_path, collapsed)`."""
    img = frame.path if frame.changed else None
    collapsed = int(
        history.maybe_compact(
            pending_image=img is not None,
            pending_text=pending_text,
            pending_stamp=stamp,
            pending_image_tokens=frame.image_tokens,
        )
    )
    return img, collapsed


def render_turn_messages(
    img: str | None, media_url: str | None, pending_text: str, stamp: str, history: Any
) -> list[dict[str, Any]]:
    """Render OpenAI chat messages using `media_url` when pre-encoded, else raw `img` path."""
    wire_img = media_url if (img is not None and media_url) else img
    msgs: list[dict[str, Any]] = history.build_messages(
        pending_image=wire_img, pending_text=pending_text, pending_stamp=stamp
    )
    return msgs


def build_turn_request(
    frame: CapturedFrame,
    pending_text: str,
    stamp: str,
    history: Any,
    *,
    media_url: str | None = None,
) -> tuple[str | None, int, list[dict[str, Any]]]:
    """Compact history for the incoming frame and render OpenAI messages."""
    img, collapsed = compact_turn_history(frame, pending_text, stamp, history)
    return img, collapsed, render_turn_messages(img, media_url, pending_text, stamp, history)


def finish_turn_metrics(
    raw_m: TurnMetrics,
    frame: CapturedFrame,
    st: StreamState,
    collapsed: int,
    reply: str,
) -> tuple[str, TurnMetrics]:
    """Attach frame metadata and sanitize repetition loops at turn end."""
    metrics = TurnMetrics(
        raw_m.turn_id,
        frame.changed,
        raw_m.ttft_ms,
        raw_m.total_ms,
        raw_m.prompt_tokens,
        raw_m.completion_tokens,
        raw_m.cached_tokens,
        raw_m.finish_reason,
        raw_m.action_text,
        raw_m.error,
        collapsed,
    )
    return finalize_reply(reply, st, metrics)
