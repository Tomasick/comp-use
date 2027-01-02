"""Goal lifecycle tracker wrapping Head 2 semantic routing with clean root-goal state."""

from __future__ import annotations

import time
from collections.abc import Callable

from adapters.semantic.async_worker import AsyncSemanticWorker
from adapters.stt_stream import classify_speech_intent
from core.semantic_types import GoalStatus, RouteDecision, RouteResult

_MAX_ROOT_GOAL_CHARS = 160
_MAX_REFINEMENT_CHARS = 60
_MAX_REFINEMENTS = 2
_MAX_ANSWER_CHARS = 80
_PUNCT_STRIP = ".,!?;:\"'()[]{}«»—-…"
_TRIVIAL_ACKS = frozenset(
    {
        "да",
        "ок",
        "окей",
        "ага",
        "угу",
        "всё",
        "все",
        "ну",
        "мм",
        "ээ",
        "хм",
        "yes",
        "yeah",
        "yep",
        "ok",
        "okay",
        "sure",
        "uh",
        "um",
    }
)


def _is_trivial_ack(text: str) -> bool:
    words = [w.lower().strip(_PUNCT_STRIP) for w in text.split() if w.strip(_PUNCT_STRIP)]
    return not words or (len(words) <= 2 and all(w in _TRIVIAL_ACKS for w in words))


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
    """Tracks immutable `root_goal`, recent refinements, and last answer for Head 2."""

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
        self.root_goal = ""
        self._refinements: list[str] = []
        self._last_answer = ""
        self.status: GoalStatus = "NONE"
        self.last_activity_s = self._clock_s()

    @property
    def goal_text(self) -> str:
        """Formatted goal context for Head 2; answer snippet appears only in `ANSWER` state."""
        if not self.root_goal:
            return ""
        base = " | ".join([self.root_goal, *self._refinements])
        if self.status == "ANSWER" and self._last_answer:
            return f"{base} -> {self._last_answer}"
        return base

    def active_goal_anchor(self) -> str:
        """Return compact anchor string for `AgentSession` goal reminders."""
        if not self.root_goal:
            return ""
        if self._refinements:
            return f"{self.root_goal} ({self._refinements[-1]})"[:_MAX_ROOT_GOAL_CHARS]
        return self.root_goal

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
        """Update structured goal state when a chunk begins or continues execution."""
        clean = " ".join(text.split())
        if decision == "NEW_GOAL" or not self.root_goal:
            self.root_goal = clean[:_MAX_ROOT_GOAL_CHARS]
            self._refinements = []
            self._last_answer = ""
        elif not _is_trivial_ack(clean):
            snippet = clean[:_MAX_REFINEMENT_CHARS]
            if snippet != self.root_goal and (
                not self._refinements or self._refinements[-1] != snippet
            ):
                self._refinements = [*self._refinements, snippet][-_MAX_REFINEMENTS:]
        self.status = "ACTIVE"
        self.last_activity_s = self._clock_s()

    def on_goal_finished(self, result_status: str, answer_text: str = "") -> None:
        """Transition goal status after `run_task()` returns."""
        self.status = "ANSWER" if result_status == "answer" else "DONE"
        if self.status == "ANSWER" and answer_text.strip():
            self._last_answer = " ".join(answer_text.split())[:_MAX_ANSWER_CHARS]
        else:
            self._last_answer = ""
        self.last_activity_s = self._clock_s()

    def reset(self) -> None:
        """Clear goal state after an explicit session reset or idle timeout."""
        self.root_goal = ""
        self._refinements = []
        self._last_answer = ""
        self.status = "NONE"
        self.last_activity_s = self._clock_s()
