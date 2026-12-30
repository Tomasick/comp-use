"""Records Python GC pauses into the active `TurnTrace` via `gc.callbacks` (Layer 2)."""

from __future__ import annotations

import gc
from typing import Any

from core.trace import TurnTrace, mono_ns


class GcPauseTracker:
    """Records Python GC pauses into the active `TurnTrace` via `gc.callbacks`."""

    def __init__(self) -> None:
        self._active: TurnTrace | None = None
        self._gc_start: dict[int, int] = {}
        self._counts = [0, 0, 0]
        self._pause_ns = 0
        self._installed = False

    def _callback(self, phase: str, info: dict[str, Any]) -> None:
        if self._active is None:
            return
        gen = int(info.get("generation", 0))
        if phase == "start":
            self._gc_start[gen] = mono_ns()
            return
        start_ns = self._gc_start.pop(gen, None)
        if start_ns is None:
            return
        dur_ns = max(0, mono_ns() - start_ns)
        self._pause_ns += dur_ns
        if 0 <= gen <= 2:
            self._counts[gen] += 1
        self._active.add_span("python_gc", start_ns, dur_ns, proc="client", meta={"gen": gen})

    def start(self) -> None:
        if not self._installed:
            gc.callbacks.append(self._callback)
            self._installed = True

    def stop(self) -> None:
        if self._installed:
            if self._callback in gc.callbacks:
                gc.callbacks.remove(self._callback)
            self._installed = False
        self._active = None
        self._gc_start.clear()

    def begin_turn(self, trace: TurnTrace) -> None:
        self._active = trace
        self._gc_start.clear()
        self._counts = [0, 0, 0]
        self._pause_ns = 0
        self.start()

    def end_turn(self) -> dict[str, Any]:
        stats = {
            "gc_pause_ms": round(self._pause_ns / 1e6, 2),
            "gc_gen0": self._counts[0],
            "gc_gen1": self._counts[1],
            "gc_gen2": self._counts[2],
        }
        self._active = None
        self._gc_start.clear()
        return stats
