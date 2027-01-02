"""Async live agent session loop with DI, streaming RIL execution, and clean SSE drain."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import engine.turn_prep as tp
import engine.turn_stream as ts
from adapters.desktop.types import CapturedFrame
from core.grammar import build_grammar
from core.prompt import DEFAULT_HYPRLAND_MACHINE, build_chain_system_prompt
from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent, RilStep
from engine import hud_emit
from engine import ports as ep
from engine.gc_tracker import GcPauseTracker
from engine.history import ConversationHistory
from engine.history_models import HistoryBudget
from engine.input_guard import BridgeInputGuard
from engine.pacer import ActionPacer, PacingProfile
from engine.ports import SessionResult as SessionResult
from engine.ports import TurnMetrics as TurnMetrics
from engine.preencode import build_session_helpers
from engine.thinking_policy import DynamicThinkingPolicy, ThinkingContext, goal_reminder
from engine.turn_exec import ChunkExecEnv
from engine.turn_trace import finish_turn_artifacts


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
        self.desktop, self.inference, self.config = desktop, inference, config or HarnessConfig()
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)
        self.monitor, self.box = self.desktop.refresh_monitors()
        prompt = build_chain_system_prompt(
            self.box,
            machine=machine,
            strict_grammar=self.config.use_grammar,
            effort=self.config.effort,
            tts_spoken_style=self.config.tts_spoken_style,
            max_chain_steps=self.config.effective_max_chain_steps,
        )
        self.history = ConversationHistory(prompt, budget=budget)
        self._grammar = build_grammar(
            enabled=self.config.use_grammar,
            max_chain_steps=self.config.effective_max_chain_steps,
        )
        self._cancel_event, self._interrupt_reason = asyncio.Event(), None
        self._input, self._last_error, self._last_action_ms = BridgeInputGuard(desktop), None, None
        self._prose_streak = self._turn_counter = self._task_counter = 0
        self._hooks, self._gc = ep.SessionHooks(), GcPauseTracker()
        self._pacer = ActionPacer(PacingProfile.from_config(self.config), clock_ms=self._clock_ms)
        self._last_frame_changed, self._current_pointer, self._last_sent_pointer = True, None, None
        self._prefetched_frame, self._need_full_frame, self._speech_queue = None, True, deque[str]()
        self._idle_memory, self._primer, self._preenc = build_session_helpers(
            self.history, self.inference, desktop, self._input, self.config, self._on_memory_event
        )
        dyn = self.config.dynamic_thinking and self.config.effort != "off"
        self._thinking = DynamicThinkingPolicy(enabled=dyn, mode=self.config.thinking_mode)
        self._last_step: RilStep | None = None
        self._bg_settle: asyncio.Task[CapturedFrame | None] | None = None
        self._last_chain_aborted = self._task_active = False
        self._last_turn_event = self._last_exec_done_ms = None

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

    def _pop_bg(self) -> asyncio.Task[CapturedFrame | None] | None:
        bg, self._bg_settle = self._bg_settle, None
        return bg

    def interrupt(self, reason: str = "interrupted") -> None:
        """Cancel the active SSE stream and release all held keys/buttons immediately."""
        self._interrupt_reason = reason
        self._cancel_event.set()
        self._idle_memory.cancel_now(), self._primer.cancel_now(), self._preenc.cancel_now()
        ts.cancel_task_now(self._pop_bg()), self._drop_prefetched()
        self._speech_queue.clear(), self._pacer.reset(), self._input.release_now()
        hud_emit.emit_interrupt(self._hooks, reason)

    def _clear_counters(self) -> None:
        self._input.clear_held(), self._pacer.reset(), self._speech_queue.clear()
        self._last_error = self._last_action_ms = self._last_exec_done_ms = None
        self._prose_streak = self._turn_counter = self._task_counter = 0
        self._current_pointer = self._last_sent_pointer = self._prefetched_frame = None
        self._need_full_frame, self._last_turn_event = True, None
        self._last_step, self._last_chain_aborted = None, False
        self._thinking.reset()

    def reset(self) -> None:
        """Clear local history and rotate Basalt's session ID."""
        self._idle_memory.reset(), self._primer.reset(), self._preenc.cancel_now()
        ts.cancel_task_now(self._pop_bg())
        self.history.clear(), self.inference.new_session(), self._clear_counters()
        hud_emit.emit_reset(self._hooks)

    def _commit_turn(self, turn: Any, metrics: ep.TurnMetrics) -> None:
        self._last_error, self._need_full_frame = metrics.error, False
        if turn.reply != "«noop!»":
            self._last_action_ms = self._clock_ms()
        self.history.append(turn)
        self.history.record_prompt_tokens(metrics.prompt_tokens, turn.reply, turn.reasoning_tokens)

    def _prepare_turn_meta(
        self, frame: CapturedFrame, pending_text: str, task: str, loop_hint: str | None = None
    ) -> tuple[float, str, str | None, int, bool]:
        self._current_pointer, now_ms = frame.pointer, self._clock_ms()
        err, rem = self._last_error or loop_hint, goal_reminder(self.history, task, pending_text)
        stamp = tp.build_turn_stamp(
            frame, tp.StampState(now_ms, self._last_action_ms, self._input.held, err, rem)
        )
        img, collapsed = tp.compact_turn_history(frame, pending_text, stamp, self.history)
        self._turn_counter += 1
        hud_emit.emit_turn_start(self._hooks, self._turn_counter, task, lang=self.config.language)
        if img is not None:
            self._last_sent_pointer = frame.pointer
            if self._hooks.on_frame is not None:
                self._hooks.on_frame(self._turn_counter, img)
        return now_ms, stamp, img, collapsed, rem is not None

    def _make_stream_deps(self) -> ts.TurnStreamDeps:
        env = ChunkExecEnv(
            self.desktop,
            self._input,
            self._pacer,
            self._cancel_event,
            self.box,
            self._current_pointer,
            self._last_frame_changed,
            self._clock_ms,
            self.config,
        )
        return ts.TurnStreamDeps(
            self.inference,
            env,
            self._hooks,
            self._turn_counter,
            self._last_sent_pointer,
            self._preenc.schedule,
        )

    def _apply_stream_result(self, deps: ts.TurnStreamDeps, sres: Any) -> Any:
        st = sres.state
        self._bg_settle, self._current_pointer = sres.bg_settle, deps.env.pointer
        self._last_step, self._last_chain_aborted = st.last_step, st.chain_aborted
        self._last_exec_done_ms, self._last_turn_event = st.action_done_ms, st.last_event
        return st

    async def _capture_for_turn(self, trace: TurnTrace) -> CapturedFrame:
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
        return frame

    async def _run_single_turn(
        self, pending_text: str, task: str, timeout_s: float | None = None
    ) -> tuple[str, ep.TurnMetrics, dict[str, Any], ep.TurnDatasetRecord, RilEvent | None] | None:
        trace = TurnTrace(turn_id=f"T{self._turn_counter + 1:03d}")
        trace.mark("turn_start")
        self._gc.begin_turn(trace)
        try:
            frame = await self._capture_for_turn(trace)
            hint = self._thinking.loop_hint(self.history.turns, frame)
            now_ms, stamp, img, collapsed, ckpt = self._prepare_turn_meta(
                frame, pending_text, task, hint
            )
            self._last_frame_changed = frame.changed
            ctx = ThinkingContext(
                pending_text, self._last_turn_event, frame, self._last_error, hint, ckpt
            )
            opts = self._thinking.build_options(
                self.config, self._grammar, self.inference, trace, ctx
            )
            media_url = await self._preenc.await_for_turn(frame.path, trace)
            msgs = tp.render_turn_messages(img, media_url, pending_text, stamp, self.history)
            deps = self._make_stream_deps()
            sres = await ts.stream_and_execute_turn(
                deps, msgs, opts, now_ms, trace, timeout_s=timeout_s
            )
            st = self._apply_stream_result(deps, sres)
            if self._cancel_event.is_set() and not (
                st.executed_steps or sres.metrics.finish_reason
            ):
                await ts.cancel_task(self._pop_bg())
                self._turn_counter -= 1
                return None
            reply, metrics = tp.finish_turn_metrics(sres.metrics, frame, st, collapsed, sres.reply)
            meta = tp.TurnMeta(pending_text, stamp, self._cancel_event.is_set(), self._task_counter)
            self._commit_turn(tp.build_history_turn(frame, st, metrics, meta), metrics)
            gc_stats = self._gc.end_turn()
        finally:
            self._gc.stop()
        actx = ep.TurnArtifactContext(
            img, frame.image_tokens if img else 0, task, stamp, pending_text, gc_stats, msgs
        )
        tr_dict, ds_rec = finish_turn_artifacts(trace, self._hooks, st, metrics, actx)
        return reply, metrics, tr_dict, ds_rec, st.last_event

    async def _release_and_emit(
        self, acc: ep.TaskAccumulator, status: str, text: str | None = None, *, release: bool = True
    ) -> ep.SessionResult:
        await ts.cancel_task(self._pop_bg())
        if release:
            self._input.release_now()
        await self._input.await_release()
        res = acc.to_result(status, text or self._interrupt_reason or "interrupted")
        hud_emit.emit_task_result(self._hooks, res)
        return res

    async def close(self) -> None:
        """Cancel and await any background idle compaction, rebake, or voice prime work."""
        await ts.cancel_task(self._pop_bg())
        await self._idle_memory.cancel_and_wait()
        await self._primer.cancel_and_wait()
        await self._preenc.cancel_and_wait()

    async def run_task(
        self,
        task: str,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
        goal_anchor: str | None = None,
    ) -> ep.SessionResult:
        """Execute a user task while preserving conversation history and Basalt KV cache."""
        self._task_active = True
        self._idle_memory.set_task_active(True)
        try:
            await self._idle_memory.cancel_and_wait()
            primed = await self._primer.take_primed_frame()
            result = await self._run_task_loop(task, timeout_s, max_turns, primed, goal_anchor)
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
            await ts.cancel_task(self._pop_bg())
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
        self,
        task: str,
        timeout_s: float,
        max_turns: int,
        primed: CapturedFrame | None = None,
        goal_anchor: str | None = None,
    ) -> ep.SessionResult:
        self._task_counter += 1
        self._cancel_event.clear()
        self._interrupt_reason, pending_text, acc = None, task.strip(), ep.TaskAccumulator.empty()
        self._drop_prefetched()
        self._prefetched_frame, self._last_turn_event = primed, None
        self._thinking.reset()
        deadline_ms = self._clock_ms() + timeout_s * 1000.0
        clean_task = (goal_anchor or pending_text).strip()
        hud_emit.emit_task_start(self._hooks, clean_task, lang=self.config.language)
        for _ in range(max_turns):
            self._last_exec_done_ms = None
            res, reply, last_ev = await self._step_task(pending_text, clean_task, deadline_ms, acc)
            if res is not None:
                return res
            pending_text = ""
            info = (reply, last_ev, self._last_step, self._last_exec_done_ms)
            self._prefetched_frame = await ts.resolve_next_prefetched_frame(
                self._pop_bg(), self._last_chain_aborted, self._make_stream_deps(), info
            )
        return await self._release_and_emit(acc, "max_turns", f"reached max_turns={max_turns}")
