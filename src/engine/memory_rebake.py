"""Background Level-2 tail warmup, Level-3 two-branch rebake, and emergency valve (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import Any

from adapters.basalt_proto import BasaltRequestOptions
from core.memory import prefilter_hot_tail
from core.memory_distill import build_distiller_messages, parse_distiller_output
from core.types import HarnessConfig
from engine.history import ConversationHistory
from engine.memory_rebake_state import (
    DEFAULT_REBAKE_POLICY,
    TERMINAL_STATUSES,
    PendingRebake,
    RebakePolicy,
    build_pending_rebake,
    remaining_sleep_ms,
)
from engine.memory_rebake_state import DISTILL_MAX_TOKENS as DISTILL_MAX_TOKENS
from engine.memory_rebake_state import WARMUP_USER_PROMPT as WARMUP_USER_PROMPT
from engine.pacer import cancellable_sleep
from engine.ports import InferencePort


class IdleMemoryManager:
    """Runs VAD-aware Level-2 `<think>` warmup and Level-3 dynamic rebake cycles."""

    def __init__(
        self,
        history: ConversationHistory,
        inference: InferencePort,
        config: HarnessConfig,
        *,
        now_hhmm: Callable[[], str] | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self._history = history
        self._inference = inference
        self._config = config
        self._now_hhmm = now_hhmm or (lambda: time.strftime("%H:%M"))
        self._on_event = on_event
        self._clock_s: Callable[[], float] = time.monotonic
        self._task: asyncio.Task[None] | None = None
        self._cancel = asyncio.Event()
        self._failed_rebake_version: int | None = None
        self._pending_rebake: PendingRebake | None = None
        self._idle_since_s: float | None = None
        self._level2_inflight = False
        self._voice_active = False
        self._task_active = False
        self._rebake_needed = False

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def mark_rebake_needed(self) -> None:
        """Flag Branch 3B so rebake executes promptly at the next task boundary."""
        self._rebake_needed = True

    def set_task_active(self, active: bool) -> None:
        """Block idle scheduling while a live `AgentSession.run_task()` is running."""
        self._task_active = active
        if active:
            self._idle_since_s = None
            self.cancel_now()

    def reset(self) -> None:
        """Cancel pending work and clear rebake/backoff flags on session reset."""
        self.cancel_now()
        self._task_active = False
        self._rebake_needed = False
        self._failed_rebake_version = None
        self._pending_rebake = None
        self._idle_since_s = None
        self._level2_inflight = False

    def notify_voice_active(self, active: bool) -> None:
        """Block or cancel idle timers while microphone VAD speech is active."""
        self._voice_active = active
        if active:
            if not self._level2_inflight:
                self.cancel_now()
            return
        if (
            not self._task_active
            and self.should_schedule()
            and (self._cancel.is_set() or self._task is None or self._task.done())
        ):
            self._start_cycle(immediate_rebake=self._rebake_needed)

    def should_schedule(self) -> bool:
        """Return True when Level-2 warmup or Level-3 rebake has pending work."""
        if not self._config.idle_compaction or self._task_active:
            return False
        if self._rebake_needed or self._history.has_unfolded_reasoning():
            return True
        if self._history.live_image_count() >= self._history.budget.idle_compact_images:
            return True
        return (
            self._history.version != self._failed_rebake_version
            and self._history.meets_soft_rebake_threshold()
        )

    def schedule_after_task(self, status: str) -> None:
        """Schedule Level-2/3 idle work after any terminal task boundary."""
        if status not in TERMINAL_STATUSES:
            return
        self._history.mark_task_completed()
        self._idle_since_s = self._clock_s()
        if not self._config.idle_compaction or self._voice_active or self._task_active:
            return
        if self._rebake_needed or self.should_schedule():
            self._start_cycle(immediate_rebake=self._rebake_needed)

    def _start_cycle(self, *, immediate_rebake: bool) -> None:
        if self._task_active:
            return
        self.cancel_now()
        self._cancel = asyncio.Event()
        self._task = asyncio.create_task(
            self._run_cycle(self._cancel, immediate_rebake=immediate_rebake)
        )

    def cancel_now(self) -> None:
        """Signal any active or waiting idle cycle to cancel immediately."""
        self._cancel.set()

    async def cancel_and_wait(self) -> None:
        """Cancel any active idle cycle and wait until its SSE stream exits cleanly."""
        self._cancel.set()
        task, self._task = self._task, None
        if task is None or task.done():
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def wait_level2_warmup(self, timeout_s: float = 0.4) -> None:
        """Let an in-flight fast Level-2 warmup finish before speculative voice priming."""
        task = self._task
        if not self._level2_inflight or task is None or task.done():
            return
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)

    async def _collect_stream(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        cancel: asyncio.Event,
    ) -> tuple[str, bool]:
        """Stream a background Basalt request to completion; return `(text, completed)`."""
        chunks: list[str] = []
        async for delta in self._inference.stream_chat(messages, options, cancel_event=cancel):
            if cancel.is_set():
                return "".join(chunks), False
            if delta.text:
                chunks.append(delta.text)
        return "".join(chunks), not cancel.is_set()

    async def _shadow_warmup(self, messages: list[dict[str, Any]], cancel: asyncio.Event) -> bool:
        """Warm `prompt-cache-root` on main `session_id` using the EXACT live `effort`."""
        opts = BasaltRequestOptions(
            max_tokens=1,
            temperature=0.0,
            effort=self._config.effort,
            grammar=None,
        )
        _, completed = await self._collect_stream(messages, opts, cancel)
        return completed

    async def _run_level2_warmup(self, cancel: asyncio.Event, snap_ver: int) -> None:
        fold_images = self._history.live_image_count() >= self._history.budget.idle_compact_images
        shadow = (
            self._history.fold_turns_shadow(self._history.turns)
            if fold_images
            else self._history.fold_reasoning_shadow(self._history.turns)
        )
        warmup_msgs = self._history.build_messages_for(
            self._history.system_prompt, shadow, trailing_user=WARMUP_USER_PROMPT
        )
        self._level2_inflight = True
        try:
            done = await self._shadow_warmup(warmup_msgs, cancel)
        finally:
            self._level2_inflight = False
        if done and self._history.commit_idle_compact(snap_ver, shadow):
            self._emit("idle_compact_committed")

    async def _warmup_and_commit_pending(
        self, cancel: asyncio.Event, pending: PendingRebake
    ) -> bool:
        msgs = self._history.build_messages_for(
            pending.new_sys, pending.remaining, trailing_user=WARMUP_USER_PROMPT
        )
        if await self._shadow_warmup(msgs, cancel) and self._history.commit_rebake(
            pending.version, pending.candidate, list(pending.remaining)
        ):
            self._pending_rebake = self._failed_rebake_version = None
            self._rebake_needed = False
            self._emit("rebake_committed")
            return True
        return False

    async def _apply_patch_and_warmup(
        self, cancel: asyncio.Event, snap_ver: int, raw: str, rollover: int, policy: RebakePolicy
    ) -> bool:
        patch = parse_distiller_output(raw)
        if patch is None:
            self._failed_rebake_version = snap_ver
            self._emit("rebake_parse_failed")
            if policy.fallback_compact:
                await self._run_level2_warmup(cancel, snap_ver)
            return False
        self._pending_rebake = build_pending_rebake(
            self._history,
            patch,
            now_hhmm=self._now_hhmm(),
            rollover_count=rollover,
            policy=policy,
            snap_ver=snap_ver,
        )
        return await self._warmup_and_commit_pending(cancel, self._pending_rebake)

    async def _run_distill_and_warmup(
        self, cancel: asyncio.Event, snap_ver: int, filtered: str, policy: RebakePolicy
    ) -> bool:
        baked = self._history.baked_memory
        rollover = len(baked.episodes) // 2 if self._history.needs_epoch_rollover() else 0
        msgs = build_distiller_messages(
            baked.ledger, filtered, rollover_episodes=baked.episodes[:rollover]
        )
        opts = BasaltRequestOptions(
            max_tokens=DISTILL_MAX_TOKENS,
            temperature=0.0,
            effort="off",
            grammar=None,
            session_id=f"{self._inference.session_id}-distill",
        )
        raw, completed = await self._collect_stream(msgs, opts, cancel)
        return (
            await self._apply_patch_and_warmup(cancel, snap_ver, raw, rollover, policy)
            if completed
            else False
        )

    async def _run_rebake(
        self,
        cancel: asyncio.Event,
        snap_ver: int,
        policy: RebakePolicy = DEFAULT_REBAKE_POLICY,
    ) -> bool:
        pending = self._pending_rebake
        if pending is not None:
            if pending.matches(snap_ver, policy):
                return await self._warmup_and_commit_pending(cancel, pending)
            if pending.version != snap_ver:
                self._pending_rebake = None
        records, kept = self._history.collect_distill_records(
            keep_recent_turns=policy.keep_recent_turns
        )
        filtered = prefilter_hot_tail(records)
        if not filtered and not self._history.needs_epoch_rollover():
            remaining = self._history.fold_turns_shadow(kept) if policy.fold_kept else kept
            warmup_msgs = self._history.build_messages_for(
                self._history.system_prompt, remaining, trailing_user=WARMUP_USER_PROMPT
            )
            if await self._shadow_warmup(warmup_msgs, cancel) and self._history.commit_rebake(
                snap_ver, self._history.baked_memory, remaining
            ):
                self._rebake_needed = False
                self._emit("rebake_noise_cleared")
                return True
            return False
        return await self._run_distill_and_warmup(cancel, snap_ver, filtered, policy)

    async def run_emergency_rebake(self, *, cancel_event: asyncio.Event | None = None) -> bool:
        """Emergency valve at ~70% non-image context: distill backlog, keep folded notes."""
        await self.cancel_and_wait()
        if cancel_event is not None and cancel_event.is_set():
            return False
        cancel = cancel_event if cancel_event is not None else asyncio.Event()
        keep_n = max(2, self._history.budget.keep_recent_images)
        return await self._run_rebake(
            cancel,
            self._history.version,
            RebakePolicy(keep_recent_turns=keep_n, fold_kept=True),
        )

    async def check_post_turn_rebake(self, cancel_event: asyncio.Event) -> None:
        """Trigger emergency rebake at ~70% non-image context or mark hard rebake."""
        if self._history.needs_emergency_rebake():
            await self.run_emergency_rebake(cancel_event=cancel_event)
        elif self._history.needs_hard_rebake():
            self.mark_rebake_needed()

    def _effective_delays(self) -> tuple[float, float, float]:
        warmup_s = max(0.0, self._config.task_tail_warmup_s)
        rebake_s = max(warmup_s, self._config.rebake_idle_s)
        hard_s = min(max(0.0, self._config.idle_debounce_s), warmup_s)
        return hard_s, warmup_s, rebake_s

    def _should_abort(self, cancel: asyncio.Event) -> bool:
        return cancel.is_set() or self._voice_active or self._task_active

    async def _run_hard_cycle(self, cancel: asyncio.Event, hard_s: float) -> None:
        rem_ms = remaining_sleep_ms(hard_s, self._idle_since_s, self._clock_s())
        if rem_ms > 0:
            await cancellable_sleep(cancel, rem_ms)
        if self._should_abort(cancel):
            return
        keep_n = 2 if len(self._history.turns) > 2 else 0
        policy = RebakePolicy(keep_recent_turns=keep_n, fold_kept=keep_n > 0, fallback_compact=True)
        await self._run_rebake(cancel, self._history.version, policy)

    async def _sleep_until(self, cancel: asyncio.Event, target_s: float) -> bool:
        rem_ms = remaining_sleep_ms(target_s, self._idle_since_s, self._clock_s())
        if rem_ms > 0:
            await cancellable_sleep(cancel, rem_ms)
        return not self._should_abort(cancel)

    async def _run_cycle(self, cancel: asyncio.Event, *, immediate_rebake: bool) -> None:
        try:
            hard_s, warmup_s, rebake_s = self._effective_delays()
            if immediate_rebake:
                await self._run_hard_cycle(cancel, hard_s)
                return
            if not await self._sleep_until(cancel, warmup_s):
                return
            if (
                self._history.has_unfolded_reasoning()
                or self._history.live_image_count() >= self._history.budget.idle_compact_images
            ):
                await self._run_level2_warmup(cancel, self._history.version)
            if (
                self._should_abort(cancel)
                or self._history.version == self._failed_rebake_version
                or not self._history.meets_soft_rebake_threshold()
            ):
                return
            if await self._sleep_until(cancel, rebake_s):
                await self._run_rebake(cancel, self._history.version)
        except Exception as exc:
            self._emit(f"idle_memory_error:{exc}")
