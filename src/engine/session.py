"""Async live agent session loop with DI, streaming RIL execution, and clean SSE drain."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import engine.turn_prep as tp
from adapters.basalt_proto import BasaltRequestOptions
from adapters.desktop.types import CapturedFrame
from core.grammar import build_grammar
from core.prompt import DEFAULT_HYPRLAND_MACHINE, build_system_prompt
from core.ril_reader import RilReader
from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent
from engine import hud_emit
from engine import ports as ep
from engine.gc_tracker import GcPauseTracker
from engine.history import ConversationHistory
from engine.history_models import HistoryBudget
from engine.input_guard import BridgeInputGuard
from engine.memory_rebake import IdleMemoryManager
from engine.pacer import ActionPacer, PacingProfile
from engine.ports import SessionResult as SessionResult
from engine.ports import TurnMetrics as TurnMetrics
from engine.settle import ChangeFilter, adjust_plan_for_elapsed, extract_focus_point, settle_desktop
from engine.thinking_policy import DynamicThinkingPolicy, ThinkingContext
from engine.turn_exec import ChunkExecEnv, execute_ril_chunk
from engine.turn_prep import StampState
from engine.turn_trace import finish_turn_artifacts
from engine.voice_prime import PrimeDeps, VoiceScreenPrimer


class AgentSession:
    """Runs tasks against a persistent Basalt conversation and desktop adapter."""

    def __init__(
        self,
        desktop: ep.DesktopPort,
        inference: ep.InferencePort,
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
            tts_spoken_style=self.config.tts_spoken_style,
        )
        self.history = ConversationHistory(prompt, budget=budget)
        self._grammar = build_grammar(enabled=self.config.use_grammar)
        self._cancel_event, self._interrupt_reason = asyncio.Event(), None
        self._input, self._last_error, self._last_action_ms = BridgeInputGuard(desktop), None, None
        self._prose_streak, self._turn_counter, self._task_counter = 0, 0, 0
        self._hooks, self._gc = ep.SessionHooks(), GcPauseTracker()
        self._pacer = ActionPacer(PacingProfile.from_config(self.config), clock_ms=self._clock_ms)
        self._last_frame_changed, self._current_pointer, self._last_sent_pointer = True, None, None
        self._prefetched_frame: CapturedFrame | None = None
        self._need_full_frame, self._speech_queue = True, deque[str]()
        self._idle_memory = IdleMemoryManager(
            self.history, self.inference, self.config, on_event=self._on_memory_event
        )
        deps = PrimeDeps(self.history, self.inference, desktop, self._input, self.config)
        self._primer = VoiceScreenPrimer(deps, on_event=self._on_memory_event)
        dyn_on = self.config.dynamic_thinking and self.config.effort != "off"
        self._thinking, self._last_turn_event = DynamicThinkingPolicy(enabled=dyn_on), None
        self._task_active, self._last_exec_done_ms = False, None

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

    def set_hooks(self, hooks: ep.SessionHooks) -> None:
        """Attach optional tracing, frame-capture, and engine-log hooks."""
        self._hooks = hooks

    def _drop_prefetched(self) -> None:
        ch = self._prefetched_frame is not None and self._prefetched_frame.changed
        self._need_full_frame, self._prefetched_frame = self._need_full_frame or ch, None

    def notify_voice_active(self, active: bool) -> None:
        """Forward microphone VAD speech state to idle memory and speculative screen priming."""
        self._idle_memory.notify_voice_active(active)
        need_full = tp.effective_need_full(self._need_full_frame, self.history.live_image_count())
        self._primer.on_voice_active(active, task_active=self._task_active, need_full=need_full)

    def interrupt(self, reason: str = "interrupted") -> None:
        """Cancel the active SSE stream and release all held keys/buttons immediately."""
        self._interrupt_reason = reason
        self._idle_memory.cancel_now()
        self._primer.cancel_now()
        self._cancel_event.set()
        self._drop_prefetched()
        self._speech_queue.clear()
        self._pacer.reset()
        self._input.release_now()
        hud_emit.emit_interrupt(self._hooks, reason)

    def _clear_counters(self) -> None:
        self._input.clear_held()
        self._pacer.reset()
        self._speech_queue.clear()
        self._last_error = self._last_action_ms = self._last_exec_done_ms = None
        self._prose_streak = self._turn_counter = self._task_counter = 0
        self._current_pointer = self._last_sent_pointer = self._prefetched_frame = None
        self._need_full_frame, self._last_turn_event = True, None
        self._thinking.reset()

    def reset(self) -> None:
        """Clear local history and rotate Basalt's session ID."""
        self._idle_memory.reset()
        self._primer.reset()
        self.history.clear()
        self.inference.new_session()
        self._clear_counters()
        hud_emit.emit_reset(self._hooks)

    async def _stream_and_execute(
        self,
        msgs: list[dict[str, Any]],
        opts: BasaltRequestOptions,
        t0: float,
        tr: TurnTrace,
        timeout_s: float | None = None,
    ) -> tuple[str, ep.TurnMetrics, ep.StreamState]:
        reader, st = RilReader(), ep.StreamState(executed_steps=[])
        hud = hud_emit.TurnHudTracker(self._hooks, self._turn_counter, lang=self.config.language)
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
                    env = ChunkExecEnv(
                        self.desktop,
                        self._input,
                        self._pacer,
                        self._cancel_event,
                        self.box,
                        self._current_pointer,
                        self._last_frame_changed,
                        self._clock_ms,
                    )
                    st.error = await execute_ril_chunk(env, reader, chunk, st, tr, hud)
                    self._current_pointer = env.pointer
        finally:
            await tp.close_async_stream(stream)
        st.normalized = st.normalized or st.raw_text.strip()
        return st.normalized, st.to_metrics(self._turn_counter, self._clock_ms() - t0), st

    def _commit_turn(self, turn: Any, metrics: ep.TurnMetrics) -> None:
        self._last_error, self._need_full_frame = metrics.error, False
        if turn.reply != "«noop!»":
            self._last_action_ms = self._clock_ms()
        self.history.append(turn)
        self.history.record_prompt_tokens(metrics.prompt_tokens, turn.reply, turn.reasoning_tokens)

    def _prepare_turn(
        self, frame: CapturedFrame, pending_text: str, task: str
    ) -> tuple[float, str, str | None, int, list[dict[str, Any]]]:
        self._current_pointer, now_ms = frame.pointer, self._clock_ms()
        stamp = tp.build_turn_stamp(
            frame, StampState(now_ms, self._last_action_ms, self._input.held, self._last_error)
        )
        img, collapsed, msgs = tp.build_turn_request(frame, pending_text, stamp, self.history)
        self._turn_counter += 1
        hud_emit.emit_turn_start(self._hooks, self._turn_counter, task, lang=self.config.language)
        if img is not None:
            self._last_sent_pointer = frame.pointer
            if self._hooks.on_frame is not None:
                self._hooks.on_frame(self._turn_counter, img)
        return now_ms, stamp, img, collapsed, msgs

    async def _run_single_turn(
        self, pending_text: str, task: str, timeout_s: float | None = None
    ) -> tuple[str, ep.TurnMetrics, dict[str, Any], ep.TurnDatasetRecord, RilEvent | None] | None:
        trace = TurnTrace(turn_id=f"T{self._turn_counter + 1:03d}")
        trace.mark("turn_start")
        self._gc.begin_turn(trace)
        try:
            with trace.span("cap_total"):
                prefetched, self._prefetched_frame = self._prefetched_frame, None
                need_full = tp.effective_need_full(
                    self._need_full_frame, self.history.live_image_count()
                )
                frame, self._need_full_frame = await tp.capture_turn_frame(
                    self.desktop, self._input, prefetched, need_full
                )
            if frame.trace:
                trace.merge(frame.trace)
            now_ms, stamp, img, collapsed, msgs = self._prepare_turn(frame, pending_text, task)
            self._last_frame_changed = frame.changed
            opts = self._thinking.build_options(
                self.config,
                self._grammar,
                self.inference,
                trace,
                ThinkingContext(pending_text, self._last_turn_event, frame),
            )
            reply, raw_m, st = await self._stream_and_execute(msgs, opts, now_ms, trace, timeout_s)
            self._last_exec_done_ms, self._last_turn_event = st.action_done_ms, st.last_event
            if self._cancel_event.is_set() and not (st.executed_steps or raw_m.finish_reason):
                self._turn_counter -= 1
                return None
            reply, metrics = tp.finish_turn_metrics(raw_m, frame, st, collapsed, reply)
            meta = tp.TurnMeta(pending_text, stamp, self._cancel_event.is_set(), self._task_counter)
            self._commit_turn(tp.build_history_turn(frame, st, metrics, meta), metrics)
            gc_stats = self._gc.end_turn()
        finally:
            self._gc.stop()
        img_tok = frame.image_tokens if img else 0
        ctx = ep.TurnArtifactContext(img, img_tok, task, stamp, pending_text, gc_stats, msgs)
        tr_dict, ds_rec = finish_turn_artifacts(trace, self._hooks, st, metrics, ctx)
        return reply, metrics, tr_dict, ds_rec, st.last_event

    async def _release_and_emit(
        self, acc: ep.TaskAccumulator, status: str, text: str | None = None, *, release: bool = True
    ) -> ep.SessionResult:
        if release:
            self._input.release_now()
        await self._input.await_release()
        res = acc.to_result(status, text or self._interrupt_reason or "interrupted")
        hud_emit.emit_task_result(self._hooks, res)
        return res

    async def close(self) -> None:
        """Cancel and await any background idle compaction, rebake, or voice prime work."""
        await self._idle_memory.cancel_and_wait()
        await self._primer.cancel_and_wait()

    async def run_task(
        self, task: str, *, timeout_s: float = 300.0, max_turns: int = 100
    ) -> ep.SessionResult:
        """Execute a user task while preserving conversation history and Basalt KV cache."""
        self._task_active = True
        self._idle_memory.set_task_active(True)
        try:
            await self._idle_memory.cancel_and_wait()
            primed = await self._primer.take_primed_frame()
            result = await self._run_task_loop(
                task, timeout_s=timeout_s, max_turns=max_turns, primed=primed
            )
        finally:
            self._task_active = False
            self._idle_memory.set_task_active(False)
        self._idle_memory.schedule_after_task(result.status)
        return result

    async def _post_turn_outcome(
        self, reply: str, last_ev: RilEvent | None, acc: ep.TaskAccumulator
    ) -> ep.SessionResult | None:
        if self._cancel_event.is_set():
            return await self._release_and_emit(acc, "interrupted", release=False)
        done, self._prose_streak = tp.resolve_completion(
            reply, last_ev, use_grammar=self.config.use_grammar, prose_streak=self._prose_streak
        )
        if done is not None:
            res = acc.to_result(done[0], done[1])
            hud_emit.emit_task_result(self._hooks, res)
            return res
        await self._idle_memory.check_post_turn_rebake(self._cancel_event)
        if self._cancel_event.is_set():
            return await self._release_and_emit(acc, "interrupted", release=False)
        return None

    async def _step_task(
        self, pending_text: str, clean_task: str, deadline_ms: float, acc: ep.TaskAccumulator
    ) -> tuple[ep.SessionResult | None, str, RilEvent | None]:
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

    async def _run_task_loop(
        self, task: str, *, timeout_s: float, max_turns: int, primed: CapturedFrame | None = None
    ) -> ep.SessionResult:
        self._task_counter += 1
        self._cancel_event.clear()
        self._interrupt_reason, pending_text, acc = None, task.strip(), ep.TaskAccumulator.empty()
        self._drop_prefetched()
        self._prefetched_frame, self._last_turn_event = primed, None
        self._thinking.reset()
        deadline_ms, clean_task = self._clock_ms() + timeout_s * 1000.0, pending_text
        hud_emit.emit_task_start(self._hooks, clean_task, lang=self.config.language)
        for _ in range(max_turns):
            self._last_exec_done_ms = None
            res, reply, last_ev = await self._step_task(pending_text, clean_task, deadline_ms, acc)
            if res is not None:
                return res
            pending_text = ""
            d, c = self._last_exec_done_ms, self.config
            spent = 0.0 if d is None else self._clock_ms() - d
            plan = adjust_plan_for_elapsed(self._pacer.plan_settle(last_ev, reply), spent)
            flt = ChangeFilter(c.min_frame_diff_pct, self._last_sent_pointer, c.focus_radius)
            focus = extract_focus_point(last_ev, self._current_pointer)
            self._prefetched_frame = await settle_desktop(
                self.desktop,
                self._cancel_event,
                plan,
                clock_ms=self._clock_ms,
                focus=focus,
                change_filter=flt,
            )
        return await self._release_and_emit(acc, "max_turns", f"reached max_turns={max_turns}")
