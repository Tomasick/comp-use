"""Voice goal controller connecting pluggable CPU STT to a persistent `AgentSession`."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from adapters.stt import SttWorker
from adapters.stt_router import STTRouter
from adapters.stt_stream import SttLogger, classify_speech_intent, format_dual_head_text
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
    ) -> None:
        self._session = session
        self._loop = loop
        self._timeout_s = timeout_s
        self._max_turns = max_turns
        self._on_result = on_result
        self._on_task_start: Callable[[str], None] | None = None
        self._active: asyncio.Task[None] | None = None
        self._interrupting = False
        self._awaiting_answer = False

    def set_task_start_hook(self, callback: Callable[[str], None] | None) -> None:
        """Register a hook invoked on the event loop right before each spoken task starts."""
        self._on_task_start = callback

    def on_barge(self, word: str) -> None:
        """Interrupt active execution immediately when a stop-word is heard."""
        self._loop.call_soon_threadsafe(self._barge_on_loop, word)

    def _barge_on_loop(self, word: str) -> None:
        self._interrupting = True
        self._awaiting_answer = False
        self._session.interrupt(f"voice stop: {word}")

    def on_correction(self, word: str) -> None:
        """Interrupt active step on a correction cue without suppressing the phrase."""
        self._loop.call_soon_threadsafe(self._correction_on_loop, word)

    def _correction_on_loop(self, word: str) -> None:
        if self._active is not None and not self._active.done():
            self._interrupting = True
            self._session.interrupt(f"voice correction: {word}")

    def on_stream_chunk(self, text: str, is_final: bool, *, intent_text: str | None = None) -> None:
        """Dispatch a confirmed streaming clause: inject into active task or start immediately."""
        self._loop.call_soon_threadsafe(self._stream_chunk_on_loop, text, is_final, intent_text)

    def _stream_chunk_on_loop(
        self, text: str, is_final: bool, intent_text: str | None = None
    ) -> None:
        del is_final
        intent = classify_speech_intent(intent_text if intent_text is not None else text)
        if intent == "reset":
            self._reset_on_loop()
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
        self._active = self._loop.create_task(self._run_coro(text, prev))

    def _reset_on_loop(self) -> None:
        prev = self._active
        self._interrupting = False
        self._awaiting_answer = False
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

    async def _run_coro(self, text: str, prev: asyncio.Task[None] | None) -> None:
        if prev is not None and not prev.done():
            with contextlib.suppress(Exception):
                await prev
        current: str | None = text
        while current:
            self._awaiting_answer = False
            if self._on_task_start is not None:
                self._on_task_start(current)
            try:
                result = await self._session.run_task(
                    current,
                    timeout_s=self._timeout_s,
                    max_turns=self._max_turns,
                )
            except Exception as exc:
                print(f"\n[voice] error: {exc}", flush=True)
                self._session.interrupt("error")
                return
            self._awaiting_answer = result.status == "answer"
            if self._on_result is not None:
                self._on_result(current, result)
            if result.status == "interrupted":
                break
            nxt = self._session.drain_queued_speech()
            current = nxt or None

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
        kind = (
            intent
            if intent in ("confirm", "correction_pause", "reset")
            else ("final_dispatch" if is_final else "stream_dispatch")
        )
        ms = stt_log.log_action(kind, chunk) if stt_log is not None else None
        tag = f" +{ms:.0f}ms" if ms is not None else ""
        label = {"confirm": " confirm", "correction_pause": " pause", "reset": " reset"}.get(
            intent, "" if is_final else " stream"
        )
        print(f"\n[voice{tag}{label}] {chunk}", flush=True)
        controller.on_stream_chunk(chunk, is_final, intent_text=e2e)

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
