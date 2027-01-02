"""Speculative screen capture and Basalt KV/media cache priming on VAD speech_start (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from adapters.basalt_proto import BasaltRequestOptions
from adapters.desktop.types import CapturedFrame
from core.types import HarnessConfig
from engine.history import ConversationHistory
from engine.input_guard import BridgeInputGuard
from engine.pacer import cancellable_sleep
from engine.ports import DesktopPort, InferencePort

PRIME_DEBOUNCE_MS = 25
PRIME_COOLDOWN_S = 1.0
PRIME_MAX_AGE_S = 10.0
PRIME_AWAIT_S = 0.6


@dataclass(frozen=True, slots=True)
class _PrimedFrame:
    frame: CapturedFrame
    history_version: int
    primed_at_s: float


@dataclass(frozen=True, slots=True)
class PrimeDeps:
    """Bundled dependencies for `VoiceScreenPrimer`."""

    history: ConversationHistory
    inference: InferencePort
    desktop: DesktopPort
    guard: BridgeInputGuard
    config: HarnessConfig
    wait_warmup: Callable[[], Awaitable[None]] | None = None


def _check_primed_freshness(
    primed: _PrimedFrame, probe: CapturedFrame, age_s: float, cfg: HarnessConfig
) -> tuple[bool, str]:
    prev_win, cur_win = primed.frame.window_sig, probe.window_sig
    if prev_win is not None and cur_win is not None and cur_win != prev_win:
        return False, "voice_prime_discarded:window"
    if not probe.changed:
        return True, "voice_prime_reused"
    if probe.changed_pct is None:
        return False, "voice_prime_discarded:changed"
    limit = (
        cfg.voice_prime_grace_diff
        if age_s <= cfg.voice_prime_grace_s
        else cfg.voice_prime_stale_diff
    )
    if probe.changed_pct <= limit:
        return True, "voice_prime_reused"
    return False, "voice_prime_discarded:diff"


class VoiceScreenPrimer:
    """Captures and pre-warms Basalt media/KV cache while the user speaks in idle mode."""

    def __init__(
        self,
        deps: PrimeDeps,
        *,
        clock_s: Callable[[], float] | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self._deps = deps
        self._clock_s = clock_s or time.monotonic
        self._on_event = on_event
        self._task: asyncio.Task[None] | None = None
        self._cancel = asyncio.Event()
        self._primed: _PrimedFrame | None = None
        self._last_prime_s: float = -PRIME_COOLDOWN_S
        self._warming: bool = False
        self._warming_version: int | None = None

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def on_voice_active(self, active: bool, *, task_active: bool, need_full: bool) -> None:
        """Start speculative priming on VAD `speech_start` while idle."""
        if task_active or not self._deps.config.voice_prime:
            self.cancel_now()
            return
        if not active:
            return
        now = self._clock_s()
        if now - self._last_prime_s < PRIME_COOLDOWN_S:
            return
        if self._task is not None and not self._task.done():
            return
        self._last_prime_s = now
        self._cancel = asyncio.Event()
        self._task = asyncio.create_task(self._run_prime(self._cancel, need_full=need_full))

    def cancel_now(self) -> None:
        """Cancel any in-flight speculative prime request."""
        self._cancel.set()

    def reset(self) -> None:
        """Cancel in-flight priming and discard cached primed frames."""
        self.cancel_now()
        self._primed = None
        self._warming = False
        self._warming_version = None
        self._last_prime_s = -PRIME_COOLDOWN_S

    async def cancel_and_wait(self) -> None:
        """Cancel any active prime task and wait for its SSE stream to close cleanly."""
        self._cancel.set()
        task, self._task = self._task, None
        if task is None or task.done():
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def _warm_frame(self, frame: CapturedFrame, cancel: asyncio.Event) -> bool:
        path = frame.path
        if path is None:
            return False
        msgs = self._deps.history.build_messages(
            pending_image=path, pending_text="", pending_stamp=""
        )
        opts = BasaltRequestOptions(
            max_tokens=1,
            temperature=0.0,
            effort=self._deps.config.effort,
            grammar=None,
        )
        completed = False
        async for _delta in self._deps.inference.stream_chat(msgs, opts, cancel_event=cancel):
            if cancel.is_set():
                return False
            completed = True
        return completed and not cancel.is_set()

    async def _has_fresh_primed_frame(self) -> bool:
        primed = self._primed
        if primed is None or primed.history_version != self._deps.history.version:
            return False
        age_s = max(0.0, self._clock_s() - primed.primed_at_s)
        if age_s > PRIME_MAX_AGE_S:
            return False
        probe = await self._deps.guard.run(self._deps.desktop.capture, probe_only=True)
        ok, _ = _check_primed_freshness(primed, probe, age_s, self._deps.config)
        if ok and not probe.changed:
            self._primed = _PrimedFrame(primed.frame, primed.history_version, self._clock_s())
        return ok

    async def _run_prime(self, cancel: asyncio.Event, *, need_full: bool) -> None:
        try:
            await cancellable_sleep(cancel, PRIME_DEBOUNCE_MS)
            if cancel.is_set():
                return
            if self._deps.wait_warmup is not None:
                await self._deps.wait_warmup()
                if cancel.is_set():
                    return
            if await self._has_fresh_primed_frame() or cancel.is_set():
                return
            frame = await self._deps.guard.run(self._deps.desktop.capture, force=need_full)
            if cancel.is_set() or not frame.changed or frame.path is None:
                return
            snap_ver = self._deps.history.version
            self._warming_version = snap_ver
            self._warming = True
            try:
                ok = await self._warm_frame(frame, cancel)
            finally:
                self._warming = False
                self._warming_version = None
            if ok and self._deps.history.version == snap_ver:
                self._primed = _PrimedFrame(frame, snap_ver, self._clock_s())
                self._emit("voice_prime_ready")
        except Exception as exc:
            self._emit(f"voice_prime_error:{exc}")

    async def take_primed_frame(self) -> CapturedFrame | None:
        """Return the primed frame if still fresh and screen pixels have not changed."""
        task = self._task
        if (
            task is not None
            and not task.done()
            and self._warming
            and self._warming_version == self._deps.history.version
        ):
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=PRIME_AWAIT_S)
            except (TimeoutError, asyncio.CancelledError, Exception):
                await self.cancel_and_wait()
            else:
                self._task = None
        else:
            await self.cancel_and_wait()
        primed, self._primed = self._primed, None
        if primed is None or primed.history_version != self._deps.history.version:
            return None
        age_s = max(0.0, self._clock_s() - primed.primed_at_s)
        if age_s > PRIME_MAX_AGE_S:
            return None
        probe = await self._deps.guard.run(self._deps.desktop.capture, probe_only=True)
        ok, event = _check_primed_freshness(primed, probe, age_s, self._deps.config)
        self._emit(event)
        return primed.frame if ok else None
