"""Async live agent session loop with DI, streaming RIL execution, and clean SSE drain."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import engine.turn_prep as tp
from adapters.basalt_proto import BasaltRequestOptions
from adapters.desktop.types import CapturedFrame
from core.grammar import build_grammar
from core.prompt import DEFAULT_HYPRLAND_MACHINE, build_system_prompt
from core.ril_reader import RilReader
from core.trace import TurnTrace, mono_ns
from core.types import HarnessConfig, RilEvent
from engine.gc_tracker import GcPauseTracker
from engine.history import ConversationHistory
from engine.history_models import HistoryBudget
from engine.hud_emit import (
    TurnHudTracker,
    emit_interrupt,
    emit_reset,
    emit_task_result,
    emit_task_start,
    emit_turn_start,
)
from engine.input_guard import BridgeInputGuard
from engine.memory_rebake import IdleMemoryManager
from engine.pacer import ActionPacer, PacingProfile
from engine.ports import (
    DesktopPort,
    InferencePort,
    SessionHooks,
    SessionResult,
    StreamState,
    TaskAccumulator,
    TurnArtifactContext,
    TurnDatasetRecord,
    TurnMetrics,
    record_exec_telemetry,
)
from engine.settle import settle_desktop
from engine.turn_prep import StampState
from engine.turn_trace import finish_turn_artifacts


class AgentSession:
    """Runs tasks against a persistent Basalt conversation and desktop adapter."""

    def __init__(
        self,
        desktop: DesktopPort,
        inference: InferencePort,
        *,
        config: HarnessConfig | None = None,
        budget: HistoryBudget | None = None,
        machine: str = DEFAULT_HYPRLAND_MACHINE,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self.desktop, self.inference = desktop, inference
        self.config = config or HarnessConfig()
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)
        self.monitor, self.box = self.desktop.refresh_monitors()
        prompt = build_system_prompt(
            self.box,
            machine=machine,
            strict_grammar=self.config.use_grammar,
            effort=self.config.effort,
        )
        self.history = ConversationHistory(prompt, budget=budget)
        self._grammar, self._cancel_event = (
            build_grammar(enabled=self.config.use_grammar),
            asyncio.Event(),
        )
        self._interrupt_reason: str | None = None
        self._input, self._last_error, self._last_action_ms = BridgeInputGuard(desktop), None, None
        self._prose_streak, self._turn_counter, self._task_counter = 0, 0, 0
        self._hooks, self._gc = SessionHooks(), GcPauseTracker()
        self._pacer = ActionPacer(PacingProfile.from_config(self.config), clock_ms=self._clock_ms)
        self._last_frame_changed, self._current_pointer = True, None
        self._prefetched_frame: CapturedFrame | None = None
        self._need_full_frame, self._speech_queue = True, deque[str]()
        self._idle_memory = IdleMemoryManager(
            self.history, self.inference, self.config, on_event=self._on_memory_event
        )

    def _on_memory_event(self, event: str) -> None:
        if self._hooks.on_memory_event is not None:
            self._hooks.on_memory_event(event)

    def inject_speech(self, text: str) -> None:
        """Queue continuation speech for the next turn without aborting SSE."""
        if cleaned := text.strip():
            self._speech_queue.append(cleaned)

    def drain_queued_speech(self) -> str:
        """Drain any queued continuation speech without aborting SSE."""
        text = " ".join(self._speech_queue)
        self._speech_queue.clear()
        return text

    def set_hooks(self, hooks: SessionHooks) -> None:
        """Attach optional tracing, frame-capture, and engine-log hooks."""
        self._hooks = hooks

    def _drop_prefetched(self) -> None:
        self._need_full_frame = self._need_full_frame or (
            self._prefetched_frame is not None and self._prefetched_frame.changed
        )
        self._prefetched_frame = None

    def notify_voice_active(self, active: bool) -> None:
        """Forward microphone VAD speech state to the idle memory manager."""
        self._idle_memory.notify_voice_active(active)

    def interrupt(self, reason: str = "interrupted") -> None:
        """Cancel the active SSE stream and release all held keys/buttons immediately."""
        self._interrupt_reason = reason
        self._idle_memory.cancel_now()
        self._cancel_event.set()
        self._drop_prefetched()
        self._speech_queue.clear()
        self._pacer.reset()
        self._input.release_now()
        emit_interrupt(self._hooks, reason)

    def reset(self) -> None:
        """Clear local history and rotate Basalt's session ID."""
        self._idle_memory.reset()
        self.history.clear()
        self.inference.new_session()
        self._input.clear_held()
        self._pacer.reset()
        self._speech_queue.clear()
        self._last_error, self._last_action_ms = None, None
        self._prose_streak, self._turn_counter, self._task_counter = 0, 0, 0
        emit_reset(self._hooks)
        self._current_pointer, self._prefetched_frame, self._need_full_frame = None, None, True

    async def _stream_and_execute(
        self,
        msgs: list[dict[str, Any]],
        opts: BasaltRequestOptions,
        t0: float,
        tr: TurnTrace,
        timeout_s: float | None = None,
    ) -> tuple[str, TurnMetrics, StreamState]:
        reader, st = RilReader(), StreamState(executed_steps=[])
        hud = TurnHudTracker(self._hooks, self._turn_counter, lang=self.config.language)
        dl = asyncio.get_running_loop().time() + timeout_s if timeout_s is not None else None
        stream = self.inference.stream_chat(
            msgs, opts, cancel_event=self._cancel_event, trace=tr, timeout_s=timeout_s
        ).__aiter__()
        try:
            while (delta := await tp.next_delta_or_cancel(stream, self._cancel_event, dl)) is not (
                None
            ):
                chunk, aborted = tp.advance_stream_chunk(
                    st, delta, self._clock_ms() - t0, self.config
                )
                hud.on_delta(delta, st.raw_text)
                if aborted:
                    break
                if chunk is not None:
                    st.error = await self._execute_chunk(reader, chunk, st, tr, hud)
        finally:
            await tp.close_async_stream(stream)
        st.normalized = st.normalized or st.raw_text.strip()
        return st.normalized, st.to_metrics(self._turn_counter, self._clock_ms() - t0), st

    async def _execute_chunk(
        self, reader: RilReader, chunk: str, st: StreamState, trace: TurnTrace, hud: TurnHudTracker
    ) -> str | None:
        if st.error is not None or self._cancel_event.is_set():
            return st.error
        for step in reader.feed(chunk):
            if self._cancel_event.is_set():
                return st.error
            if isinstance(step, RilEvent) and step.name == "note":
                st.note = step.args[0][:160].strip() if step.args else st.note
                continue
            problem = tp.validate_runtime_step(step, self.box, self._current_pointer)
            if problem is not None:
                return problem
            trace.marks.setdefault("action_parsed", mono_ns())
            self._current_pointer = hud.on_step(step, chunk, self._current_pointer, self.box)
            await self._pacer.pace_before_execute(
                step, self._cancel_event, frame_changed=self._last_frame_changed
            )
            if self._cancel_event.is_set():
                return st.error
            record_exec_telemetry(await self._input.run(self.desktop.execute, step), trace, st)
            self._pacer.record_step(step)
            if isinstance(step, RilEvent):
                st.last_event = step
                self._input.observe_event(step)
        return None

    def _commit_turn(self, turn: Any, metrics: TurnMetrics) -> None:
        self._last_error, self._need_full_frame = metrics.error, False
        if turn.reply != "«noop!»":
            self._last_action_ms = self._clock_ms()
        self.history.append(turn)
        self.history.record_prompt_tokens(metrics.prompt_tokens, turn.reply, turn.reasoning_tokens)

    def _prepare_turn(
        self, frame: CapturedFrame, pending_text: str, task: str
    ) -> tuple[float, str, str | None, int, list[dict[str, Any]]]:
        self._current_pointer, now_ms = frame.pointer, self._clock_ms()
        st = StampState(now_ms, self._last_action_ms, self._input.held, self._last_error)
        stamp, img = tp.build_turn_stamp(frame, st), (frame.path if frame.changed else None)
        collapsed = self.history.maybe_compact(
            pending_image=img is not None,
            pending_text=pending_text,
            pending_stamp=stamp,
            pending_image_tokens=frame.image_tokens,
        )
        self._turn_counter += 1
        emit_turn_start(self._hooks, self._turn_counter, task, lang=self.config.language)
        if img is not None and self._hooks.on_frame is not None:
            self._hooks.on_frame(self._turn_counter, img)
        msgs = self.history.build_messages(
            pending_image=img, pending_text=pending_text, pending_stamp=stamp
        )
        return now_ms, stamp, img, collapsed, msgs

    async def _run_single_turn(
        self, pending_text: str, task: str, timeout_s: float | None = None
    ) -> tuple[str, TurnMetrics, dict[str, Any], TurnDatasetRecord, RilEvent | None] | None:
        trace = TurnTrace(turn_id=f"T{self._turn_counter + 1:03d}")
        trace.mark("turn_start")
        self._gc.begin_turn(trace)
        try:
            with trace.span("cap_total"):
                prefetched, self._prefetched_frame = self._prefetched_frame, None
                frame, self._need_full_frame = await tp.capture_turn_frame(
                    self.desktop, self._input, prefetched, self._need_full_frame
                )
            if frame.trace:
                trace.merge(frame.trace)
            now_ms, stamp, img, collapsed, msgs = self._prepare_turn(frame, pending_text, task)
            self._last_frame_changed = frame.changed
            opts = tp.build_request_options(self.config, self._grammar)
            reply, raw_m, st = await self._stream_and_execute(msgs, opts, now_ms, trace, timeout_s)
            metrics = replace(raw_m, frame_changed=frame.changed, collapsed_images=collapsed)
            if self._cancel_event.is_set() and not (st.executed_steps or metrics.finish_reason):
                self._turn_counter -= 1
                return None
            reply, metrics = tp.finalize_reply(reply, st, metrics)
            meta = tp.TurnMeta(pending_text, stamp, self._cancel_event.is_set(), self._task_counter)
            self._commit_turn(tp.build_history_turn(frame, st, metrics, meta), metrics)
            gc_stats = self._gc.end_turn()
        finally:
            self._gc.stop()
        img_tok = frame.image_tokens if img else 0
        ctx = TurnArtifactContext(img, img_tok, task, stamp, pending_text, gc_stats, msgs)
        tr_dict, ds_rec = finish_turn_artifacts(trace, self._hooks, st, metrics, ctx)
        return reply, metrics, tr_dict, ds_rec, st.last_event

    async def _release_and_emit(
        self, acc: TaskAccumulator, status: str, text: str | None = None, *, release: bool = True
    ) -> SessionResult:
        if release:
            self._input.release_now()
        await self._input.await_release()
        res = acc.to_result(status, text or self._interrupt_reason or "interrupted")
        emit_task_result(self._hooks, res)
        return res

    async def close(self) -> None:
        """Cancel and await any background idle compaction or rebake work."""
        await self._idle_memory.cancel_and_wait()

    async def run_task(
        self, task: str, *, timeout_s: float = 300.0, max_turns: int = 100
    ) -> SessionResult:
        """Execute a user task while preserving conversation history and Basalt KV cache."""
        self._idle_memory.set_task_active(True)
        try:
            await self._idle_memory.cancel_and_wait()
            result = await self._run_task_loop(task, timeout_s=timeout_s, max_turns=max_turns)
        finally:
            self._idle_memory.set_task_active(False)
        self._idle_memory.schedule_after_task(result.status)
        return result

    async def _post_turn_outcome(
        self, reply: str, last_ev: RilEvent | None, acc: TaskAccumulator
    ) -> SessionResult | None:
        if self._cancel_event.is_set():
            return await self._release_and_emit(acc, "interrupted", release=False)
        done, self._prose_streak = tp.resolve_completion(
            reply, last_ev, use_grammar=self.config.use_grammar, prose_streak=self._prose_streak
        )
        if done is not None:
            res = acc.to_result(done[0], done[1])
            emit_task_result(self._hooks, res)
            return res
        if self.history.needs_emergency_rebake():
            await self._idle_memory.run_emergency_rebake(cancel_event=self._cancel_event)
            if self._cancel_event.is_set():
                return await self._release_and_emit(acc, "interrupted", release=False)
        elif self.history.needs_hard_rebake():
            self._idle_memory.mark_rebake_needed()
        return None

    async def _step_task(
        self, pending_text: str, clean_task: str, deadline_ms: float, acc: TaskAccumulator
    ) -> tuple[SessionResult | None, str, RilEvent | None]:
        if self._cancel_event.is_set():
            return await self._release_and_emit(acc, "interrupted", release=False), "", None
        remaining_s = (deadline_ms - self._clock_ms()) / 1000.0
        if remaining_s <= 0:
            return await self._release_and_emit(acc, "timeout", "task timed out"), "", None
        extra = self.drain_queued_speech()
        text = f"{pending_text} {extra}".strip() if extra else pending_text
        try:
            outcome = await self._run_single_turn(text, clean_task, remaining_s)
        except TimeoutError:
            return await self._release_and_emit(acc, "timeout", "task timed out"), "", None
        if outcome is None:
            return await self._release_and_emit(acc, "interrupted", release=False), "", None
        reply, metrics, tr_dict, ds_rec, last_ev = outcome
        acc.add(metrics, tr_dict, ds_rec)
        return await self._post_turn_outcome(reply, last_ev, acc), reply, last_ev

    async def _run_task_loop(self, task: str, *, timeout_s: float, max_turns: int) -> SessionResult:
        self._task_counter += 1
        self._cancel_event.clear()
        self._interrupt_reason, pending_text, acc = None, task.strip(), TaskAccumulator.empty()
        self._drop_prefetched()
        deadline_ms, clean_task = self._clock_ms() + timeout_s * 1000.0, pending_text
        emit_task_start(self._hooks, clean_task, lang=self.config.language)
        for _ in range(max_turns):
            res, reply, last_ev = await self._step_task(pending_text, clean_task, deadline_ms, acc)
            if res is not None:
                return res
            pending_text = ""
            plan = self._pacer.plan_settle(last_ev, reply)
            self._prefetched_frame = await settle_desktop(
                self.desktop, self._cancel_event, plan, clock_ms=self._clock_ms
            )
        return await self._release_and_emit(acc, "max_turns", f"reached max_turns={max_turns}")
