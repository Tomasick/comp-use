"""Goal lifecycle tracker wrapping Head 2 semantic routing with heuristic fallback."""

from __future__ import annotations

import time
from collections.abc import Callable

from adapters.semantic.async_worker import AsyncSemanticWorker
from adapters.stt_stream import classify_speech_intent
from core.semantic_types import GoalStatus, RouteDecision, RouteResult

_MAX_GOAL_TEXT_CHARS = 240


def _heuristic_route(intent_text: str, *, active: bool, awaiting_answer: bool) -> RouteResult:
    intent = classify_speech_intent(intent_text)
    if intent in ("confirm", "correction_pause"):
        if not active and not awaiting_answer:
            return RouteResult("NOISE", 1.0, 0.0)
        if intent == "correction_pause":
            return RouteResult("CORRECT_GOAL", 1.0, 0.0)
        return RouteResult("CONTINUE_GOAL", 1.0, 0.0)
    if active:
        return RouteResult("CONTINUE_GOAL", 1.0, 0.0)
    return RouteResult("NEW_GOAL", 1.0, 0.0)


class VoiceGoalTracker:
    """Tracks the current logical goal and classifies incoming utterances via Head 2."""

    def __init__(
        self,
        semantic_worker: AsyncSemanticWorker | None = None,
        *,
        idle_reset_s: float = 300.0,
        clock_s: Callable[[], float] | None = None,
    ) -> None:
        self._worker = semantic_worker
        self._idle_reset_s = idle_reset_s
        self._clock_s = clock_s or time.monotonic
        self.goal_text = ""
        self.status: GoalStatus = "NONE"
        self.last_activity_s = self._clock_s()

    def _expire_if_idle(self, active: bool) -> None:
        if active or self.status == "NONE" or self._idle_reset_s <= 0.0:
            return
        if self._clock_s() - self.last_activity_s > self._idle_reset_s:
            self.reset()

    def route_chunk(
        self,
        text: str,
        *,
        active: bool,
        awaiting_answer: bool,
        intent_text: str | None = None,
    ) -> RouteResult:
        """Classify `text` into `CONTINUE_GOAL`, `CORRECT_GOAL`, `NEW_GOAL`, or `NOISE`."""
        self._expire_if_idle(active)
        if self._worker is None:
            return _heuristic_route(
                intent_text if intent_text is not None else text,
                active=active,
                awaiting_answer=awaiting_answer,
            )
        try:
            return self._worker.route(self.status, self.goal_text, text)
        except (RuntimeError, TimeoutError):
            return _heuristic_route(
                intent_text if intent_text is not None else text,
                active=active,
                awaiting_answer=awaiting_answer,
            )

    def on_goal_dispatched(self, text: str, decision: RouteDecision) -> None:
        """Update tracked goal context when a chunk begins or continues execution."""
        clean = " ".join(text.split())
        if decision == "NEW_GOAL" or not self.goal_text:
            self.goal_text = clean[:_MAX_GOAL_TEXT_CHARS]
        else:
            merged = f"{self.goal_text} | {clean}"
            self.goal_text = merged[-_MAX_GOAL_TEXT_CHARS:]
        self.status = "ACTIVE"
        self.last_activity_s = self._clock_s()

    def on_goal_finished(self, result_status: str, answer_text: str = "") -> None:
        """Transition goal status after `run_task()` returns."""
        self.status = "ANSWER" if result_status == "answer" else "DONE"
        if answer_text.strip() and self.status == "ANSWER":
            snippet = " ".join(answer_text.split())[:100]
            if snippet not in self.goal_text:
                self.goal_text = f"{self.goal_text} -> {snippet}"[-_MAX_GOAL_TEXT_CHARS:]
        self.last_activity_s = self._clock_s()

    def reset(self) -> None:
        """Clear goal state after an explicit session reset or idle timeout."""
        self.goal_text = ""
        self.status = "NONE"
        self.last_activity_s = self._clock_s()
