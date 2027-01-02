"""Voice goal controller connecting pluggable CPU STT to a persistent `AgentSession`."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from adapters.semantic.async_worker import AsyncSemanticWorker
from adapters.stt import SttWorker
from adapters.stt_router import STTRouter
from adapters.stt_stream import SttLogger, classify_speech_intent, format_dual_head_text
from app.voice_goal import VoiceGoalTracker
from core.semantic_types import RouteDecision, RouteResult
from engine.ports import SessionResult


def make_stt_log_path(runs_dir: Path) -> Path:
    """Return a timestamped JSONL log path for raw STT events and dispatch latencies."""
    return runs_dir / f"stt-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"


class VoiceSessionPort(Protocol):
    """Minimal async session contract used by `VoiceController`."""

    def interrupt(self, reason: str = "interrupted") -> None: ...

    def reset(self) -> None: ...

    def inject_speech(self, text: str) -> None: ...

    def drain_queued_speech(self) -> str: ...

    def run_task(
        self,
        task: str,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
        goal_anchor: str | None = None,
    ) -> Awaitable[SessionResult]: ...


class VoiceController:
    """Schedules spoken commands on an `asyncio` loop with instant barge-in cancellation."""

    def __init__(
        self,
        session: VoiceSessionPort,
        loop: asyncio.AbstractEventLoop,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
        on_result: Callable[[str, SessionResult], None] | None = None,
        goal_tracker: VoiceGoalTracker | None = None,
    ) -> None:
        self._session = session
        self._loop = loop
        self._timeout_s = timeout_s
        self._max_turns = max_turns
        self._on_result = on_result
        self._goal_tracker = goal_tracker
        self._on_task_start: Callable[[str], None] | None = None
        self._on_goal_start: Callable[[str, RouteDecision], None] | None = None
        self._on_route_log: Callable[[str, RouteResult], None] | None = None
        self._on_interrupt: Callable[[], None] | None = None
        self._active: asyncio.Task[None] | None = None
        self._interrupting = False
        self._awaiting_answer = False

    def set_task_start_hook(self, callback: Callable[[str], None] | None) -> None:
        """Register a hook invoked on the event loop right before each spoken task starts."""
        self._on_task_start = callback

    def set_goal_hooks(
        self,
        *,
        on_goal_start: Callable[[str, RouteDecision], None] | None = None,
        on_route_log: Callable[[str, RouteResult], None] | None = None,
    ) -> None:
        """Register hooks for goal-directory selection and Head 2 route telemetry."""
        self._on_goal_start = on_goal_start
        self._on_route_log = on_route_log

    def set_interrupt_hook(self, callback: Callable[[], None] | None) -> None:
        """Register a hook fired immediately on barge-in or voice correction."""
        self._on_interrupt = callback

    def on_barge(self, word: str) -> None:
        """Interrupt active execution immediately when a stop-word is heard."""
        if self._on_interrupt is not None:
            self._on_interrupt()
        self._loop.call_soon_threadsafe(self._barge_on_loop, word)

    def _barge_on_loop(self, word: str) -> None:
        self._interrupting = True
        self._awaiting_answer = False
        self._session.interrupt(f"voice stop: {word}")

    def on_correction(self, word: str) -> None:
        """Interrupt active step on a correction cue without suppressing the phrase."""
        if self._on_interrupt is not None:
            self._on_interrupt()
        self._loop.call_soon_threadsafe(self._correction_on_loop, word)

    def _correction_on_loop(self, word: str) -> None:
        if self._active is not None and not self._active.done():
            self._interrupting = True
            self._session.interrupt(f"voice correction: {word}")

    def on_stream_chunk(
        self,
        text: str,
        is_final: bool,
        *,
        intent_text: str | None = None,
        same_utterance: bool = False,
    ) -> None:
        """Dispatch a confirmed streaming clause: inject into active task or start immediately."""
        self._loop.call_soon_threadsafe(
            self._stream_chunk_on_loop, text, is_final, intent_text, same_utterance
        )

    def _stream_chunk_on_loop(
        self,
        text: str,
        is_final: bool,
        intent_text: str | None = None,
        same_utterance: bool = False,
    ) -> None:
        del is_final
        raw_intent_text = intent_text if intent_text is not None else text
        intent = classify_speech_intent(raw_intent_text)
        if intent == "reset":
            self._reset_on_loop()
            return
        if self._goal_tracker is not None:
            self._route_with_tracker(text, raw_intent_text, intent, same_utterance=same_utterance)
            return
        if intent in ("confirm", "correction_pause"):
            if self._active is not None and not self._active.done():
                self._interrupting = True
                reason = (
                    f"voice confirmed: {text}" if intent == "confirm" else f"voice pause: {text}"
                )
                self._session.interrupt(reason)
                return
            if not self._awaiting_answer:
                return
            self._awaiting_answer = False
        if self._active is not None and not self._active.done() and not self._interrupting:
            self._session.inject_speech(text)
            return
        self._interrupting = False
        prev = self._active
        self._active = self._loop.create_task(self._run_coro(text, prev, "NEW_GOAL"))

    def _route_with_tracker(
        self,
        text: str,
        raw_intent_text: str,
        intent: str,
        *,
        same_utterance: bool = False,
    ) -> None:
        tracker = self._goal_tracker
        if tracker is None:
            return
        active = self._active is not None and not self._active.done()
        res = tracker.route_chunk(
            raw_intent_text,
            active=active,
            awaiting_answer=self._awaiting_answer,
            intent_text=raw_intent_text,
        )
        if same_utterance and res.decision == "NEW_GOAL":
            res = RouteResult("CONTINUE_GOAL", res.confidence, res.latency_ms)
        if self._on_route_log is not None:
            self._on_route_log(text, res)
        if res.decision == "NOISE":
            if active and intent in ("confirm", "correction_pause"):
                self._interrupting = True
                self._session.interrupt(f"voice confirmed: {text}")
            return
        if res.decision == "CORRECT_GOAL" and active:
            self._interrupting = True
            self._session.interrupt(f"voice correction: {text}")
            prev = self._active
            self._active = self._loop.create_task(self._run_coro(text, prev, "CORRECT_GOAL"))
            return
        if res.decision == "CONTINUE_GOAL" and active and not self._interrupting:
            tracker.on_goal_dispatched(text, "CONTINUE_GOAL")
            self._session.inject_speech(text)
            return
        if res.decision == "NEW_GOAL" and active and not self._interrupting:
            self._interrupting = True
            self._session.interrupt(f"new goal: {text}")
        self._interrupting = False
        self._awaiting_answer = False
        prev = self._active
        self._active = self._loop.create_task(self._run_coro(text, prev, res.decision))

    def _reset_on_loop(self) -> None:
        prev = self._active
        self._interrupting = False
        self._awaiting_answer = False
        if self._goal_tracker is not None:
            self._goal_tracker.reset()
        self._session.interrupt("superseded by new voice command")
        if prev is None or prev.done():
            self._session.reset()
            print("[voice] Session reset.", flush=True)
        else:
            self._active = self._loop.create_task(self._reset_after(prev))

    async def _reset_after(self, prev: asyncio.Task[None]) -> None:
        with contextlib.suppress(Exception):
            await prev
        self._session.reset()
        print("[voice] Session reset.", flush=True)

    async def _run_coro(
        self,
        text: str,
        prev: asyncio.Task[None] | None,
        decision: RouteDecision = "NEW_GOAL",
    ) -> None:
        if prev is not None and not prev.done():
            with contextlib.suppress(Exception):
                await prev
        current: str | None = text
        cur_decision: RouteDecision = decision
        while current:
            self._awaiting_answer = False
            if self._goal_tracker is not None:
                self._goal_tracker.on_goal_dispatched(current, cur_decision)
            if self._on_goal_start is not None:
                self._on_goal_start(current, cur_decision)
            if self._on_task_start is not None:
                self._on_task_start(current)
            anchor = self._goal_tracker.active_goal_anchor() if self._goal_tracker else None
            try:
                result = await self._session.run_task(
                    current,
                    timeout_s=self._timeout_s,
                    max_turns=self._max_turns,
                    goal_anchor=anchor,
                )
            except Exception as exc:
                print(f"\n[voice] error: {exc}", flush=True)
                self._session.interrupt("error")
                return
            self._awaiting_answer = result.status == "answer"
            if self._goal_tracker is not None:
                self._goal_tracker.on_goal_finished(result.status, result.text)
            if self._on_result is not None:
                self._on_result(current, result)
            if result.status == "interrupted":
                break
            nxt = self._session.drain_queued_speech()
            current = nxt or None
            cur_decision = "CONTINUE_GOAL"

    async def wait_idle(self) -> None:
        """Wait for the currently scheduled spoken task to finish."""
        if self._active is not None and not self._active.done():
            await self._active


@dataclass(frozen=True, slots=True)
class VoiceRouterOptions:
    """Routing options passed from CLI/config into `build_voice_router`."""

    stop_words: tuple[str, ...] = ()
    correction_words: tuple[str, ...] = ()
    stream_split: str = "committed"
    semantic_worker: AsyncSemanticWorker | None = None


def build_voice_router(
    controller: VoiceController,
    stt_log: SttLogger | None,
    on_partial: Callable[[str, str], None] | None = None,
    on_voice_active: Callable[[bool], None] | None = None,
    options: VoiceRouterOptions | None = None,
) -> STTRouter:
    """Wire streaming clause dispatch, soft corrections, barge-in, and STT logging."""
    opts = options or VoiceRouterOptions()

    def _on_barge(word: str) -> None:
        if stt_log is not None:
            stt_log.log_action("barge_in", word)
        controller.on_barge(word)

    def _on_correction(word: str) -> None:
        ms = stt_log.log_action("correction", word) if stt_log is not None else None
        print(f"\n[voice{f' +{ms:.0f}ms' if ms is not None else ''} correction] {word}", flush=True)
        controller.on_correction(word)

    def _on_stream_parts(e2e: str, raw: str, is_final: bool) -> None:
        intent = classify_speech_intent(e2e)
        chunk = format_dual_head_text(e2e, raw)
        is_special = intent in ("confirm", "correction_pause", "reset")
        kind = intent if is_special else ("final_dispatch" if is_final else "stream_dispatch")
        ms = stt_log.log_action(kind, chunk) if stt_log is not None else None
        tag = f" +{ms:.0f}ms" if ms is not None else ""
        label = {"confirm": " confirm", "correction_pause": " pause", "reset": " reset"}.get(
            intent, "" if is_final else " stream"
        )
        print(f"\n[voice{tag}{label}] {chunk}", flush=True)
        controller.on_stream_chunk(
            chunk, is_final, intent_text=e2e, same_utterance=router.is_same_utterance_chunk
        )

    router = STTRouter(
        on_barge=_on_barge, on_partial=on_partial, stop_words=opts.stop_words or None
    )
    router.configure_streaming(
        on_stream_parts=_on_stream_parts,
        on_correction=_on_correction,
        on_event=stt_log.log_event if stt_log is not None else None,
        correction_words=opts.correction_words or None,
        stream_split=opts.stream_split,
    )
    router.set_semantic_worker(opts.semantic_worker)
    if on_voice_active is not None:
        router.add_voice_state_hook(on_voice_active)
    return router


def run_voice_dry_run(worker: SttWorker) -> None:
    """Run the configured STT backend in dry-run mode printing partials and commands."""
    router = STTRouter(
        on_partial=lambda e2e, _d: print(f"[partial] {e2e}", flush=True) if e2e else None,
        on_barge=lambda word: print(f"[BARGE-IN] stop word: {word}", flush=True),
        on_utterance=lambda text: print(f"[VOICE COMMAND] {text}", flush=True),
    )
    try:
        worker.run(
            router,
            on_ready=lambda: print(f"{worker.backend_name} STT ready (dry-run).", flush=True),
        )
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
