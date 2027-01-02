"""Speculative background frame pre-encoding for Basalt `POST /v1/vision/encode` (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any

from adapters.basalt_proto import BasaltError, PreencodedMedia
from adapters.desktop.types import CapturedFrame
from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent, RilStep
from engine.history import ConversationHistory
from engine.input_guard import BridgeInputGuard
from engine.memory_rebake import IdleMemoryManager
from engine.pacer import ActionPacer
from engine.ports import DesktopPort, InferencePort
from engine.settle import ChangeFilter, adjust_plan_for_elapsed, extract_focus_point, settle_desktop
from engine.voice_prime import PrimeDeps, VoiceScreenPrimer


def build_session_helpers(
    history: ConversationHistory,
    inference: InferencePort,
    desktop: DesktopPort,
    guard: BridgeInputGuard,
    config: HarnessConfig,
    on_event: Any,
) -> tuple[IdleMemoryManager, VoiceScreenPrimer, FramePreencoder]:
    """Construct the session's idle memory, voice primer, and frame pre-encoder helpers."""
    idle = IdleMemoryManager(history, inference, config, on_event=on_event)
    primer = VoiceScreenPrimer(
        PrimeDeps(history, inference, desktop, guard, config, wait_warmup=idle.wait_level2_warmup),
        on_event=on_event,
    )
    return idle, primer, FramePreencoder(inference, enabled=config.preencode)


@dataclass(frozen=True, slots=True)
class SettleRequest:
    """Bundled state for post-action settle polling and optional pre-encoding."""

    reply: str
    last_ev: RilEvent | None
    spent_ms: float
    last_sent_pointer: tuple[int, int] | None
    current_pointer: tuple[int, int] | None
    on_frame_ready: Any = None
    last_step: RilStep | None = None


async def settle_next_frame(
    desktop: DesktopPort,
    cancel_event: asyncio.Event,
    pacer: ActionPacer,
    config: HarnessConfig,
    req: SettleRequest,
    clock_ms: Any,
) -> CapturedFrame | None:
    """Plan and run post-action settle polling with optional speculative pre-encoding."""
    plan = adjust_plan_for_elapsed(
        pacer.plan_settle(req.last_ev, req.reply, last_step=req.last_step), req.spent_ms
    )
    flt = ChangeFilter(
        config.min_frame_diff_pct, req.last_sent_pointer, config.focus_radius, req.on_frame_ready
    )
    focus = extract_focus_point(req.last_ev, req.current_pointer)
    return await settle_desktop(
        desktop, cancel_event, plan, clock_ms=clock_ms, focus=focus, change_filter=flt
    )


class FramePreencoder:
    """Starts best-effort ViT pre-encoding on a settled frame path before the turn request fires."""

    def __init__(self, inference: Any, *, enabled: bool = True) -> None:
        self._inference = inference
        self._enabled = enabled
        self._task: asyncio.Task[PreencodedMedia | None] | None = None
        self._path: str | None = None
        self._cancel = asyncio.Event()

    def schedule(self, path: str | None) -> None:
        """Kick off background pre-encoding for `path` if supported and not already in flight."""
        if not self._enabled or not path or path == self._path:
            return
        if not callable(getattr(self._inference, "preencode_image", None)):
            return
        self.cancel_now()
        cancel = asyncio.Event()
        self._path, self._cancel = path, cancel
        self._task = asyncio.create_task(self._run(path, cancel))

    async def _run(self, path: str, cancel: asyncio.Event) -> PreencodedMedia | None:
        try:
            return await self._inference.preencode_image(path, cancel_event=cancel)
        except (asyncio.CancelledError, OSError, ValueError, TimeoutError):
            return None

    def cancel_now(self) -> None:
        """Signal any in-flight pre-encode request to abort and forget its path."""
        self._cancel.set()
        self._path = None

    async def cancel_and_wait(self) -> None:
        """Abort any active background pre-encode task and wait for it to settle cleanly."""
        self.cancel_now()
        task, self._task = self._task, None
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def await_if_matching(
        self, path: str | None, *, timeout_s: float = 0.5
    ) -> PreencodedMedia | None:
        """Await the in-flight pre-encode when it matches `path`, else cancel and return None."""
        task, active_path = self._task, self._path
        if task is None or not path or path != active_path:
            self.cancel_now()
            return None
        self._task = self._path = None
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)
        except BasaltError:
            raise
        except (asyncio.CancelledError, TimeoutError, Exception):
            return None

    async def await_for_turn(
        self, path: str | None, trace: TurnTrace, *, timeout_s: float = 0.5
    ) -> str | None:
        """Await a matching pre-encode inside a `preencode_wait` trace span; return `media://`."""
        if self._task is None or not path or path != self._path:
            self.cancel_now()
            return None
        with trace.span("preencode_wait"):
            res = await self.await_if_matching(path, timeout_s=timeout_s)
        if res is None or not res.media_handle:
            return None
        handle = res.media_handle
        return handle if handle.startswith("media://") else f"media://{handle}"
