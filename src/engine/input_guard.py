"""Async bridge execution guard and held-input release coordinator (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any

from core.types import RilEvent
from engine.ports import DesktopPort, update_held_state


class BridgeInputGuard:
    """Tracks held keys/buttons and safely releases them during blocking bridge calls."""

    def __init__(self, desktop: DesktopPort) -> None:
        self._desktop = desktop
        self.held: list[str] = []
        self._in_call = False
        self._pending_release: asyncio.Task[None] | None = None

    def clear_held(self) -> None:
        """Forget locally tracked held modifiers without issuing IPC."""
        self.held.clear()

    def observe_event(self, event: RilEvent) -> None:
        """Update tracked held modifiers after executing a RIL event."""
        update_held_state(self.held, event)

    async def run[T](self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute a synchronous desktop adapter method off the event loop."""
        self._in_call = True
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        finally:
            self._in_call = False

    def _release_safe(self) -> None:
        with contextlib.suppress(OSError, RuntimeError):
            self._desktop.release_all()

    def release_now(self) -> None:
        """Release all held inputs immediately without blocking an in-flight bridge call."""
        self.held.clear()
        if self._in_call:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._release_safe()
            else:
                self._pending_release = loop.create_task(asyncio.to_thread(self._release_safe))
            return
        self._release_safe()

    async def await_release(self) -> None:
        """Wait for any background `release_all()` scheduled during an interrupt."""
        if self._pending_release is not None:
            task, self._pending_release = self._pending_release, None
            await task
