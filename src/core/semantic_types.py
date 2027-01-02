"""Pure Layer 0 contracts for the bilingual dual-head semantic STT router."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

GoalStatus = Literal["NONE", "ACTIVE", "DONE", "ANSWER"]
RouteDecision = Literal["CONTINUE_GOAL", "CORRECT_GOAL", "NEW_GOAL", "NOISE"]

ROUTE_LABELS: tuple[RouteDecision, ...] = (
    "CONTINUE_GOAL",
    "CORRECT_GOAL",
    "NEW_GOAL",
    "NOISE",
)
SPLIT_TAIL_MARKER = "[TAIL]"
_SPLIT_PUNCT_STRIP = ".,!?;:\"'()[]{}«»—-…"


def normalize_split_words(words: Sequence[str]) -> list[str]:
    """Lowercase and strip surrounding punctuation per word, preserving 1:1 length."""
    out: list[str] = []
    for word in words:
        lowered = word.lower()
        stripped = lowered.strip(_SPLIT_PUNCT_STRIP)
        out.append(stripped or lowered)
    return out


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Head 1 output: optional index inside `open_words` after which to dispatch."""

    split_word_idx: int | None
    confidence: float
    latency_ms: float


@dataclass(frozen=True, slots=True)
class RouteResult:
    """Head 2 output: goal-lifecycle decision for one finalized or split speech chunk."""

    decision: RouteDecision
    confidence: float
    latency_ms: float


@dataclass(frozen=True, slots=True)
class RouteGateConfig:
    """Risk-aware confidence gates and temperature calibration for Head 2 decoding."""

    noise_min_conf: float = 0.60
    correct_min_conf: float = 0.72
    new_goal_min_conf: float = 0.68
    temperature: float = 1.0


def format_split_input(open_words: Sequence[str], tail_words: Sequence[str]) -> str:
    """Format stable `open_words` and volatile lookahead `tail_words` for Head 1."""
    open_part = " ".join(w for w in open_words if w)
    tail_part = " ".join(w for w in tail_words if w)
    if not tail_part:
        return open_part
    if not open_part:
        return f"{SPLIT_TAIL_MARKER} {tail_part}"
    return f"{open_part} {SPLIT_TAIL_MARKER} {tail_part}"


def format_route_input(status: GoalStatus, goal_text: str, chunk_text: str) -> str:
    """Format active goal context and incoming speech chunk for legacy single-seq Head 2."""
    goal_clean = " ".join(goal_text.split())
    chunk_clean = " ".join(chunk_text.split())
    if status == "NONE" or not goal_clean:
        return f"[{status}] [SEP] {chunk_clean}"
    return f"[{status}] {goal_clean} [SEP] {chunk_clean}"


def format_route_pair(status: GoalStatus, goal_text: str, chunk_text: str) -> tuple[str, str]:
    """Format active goal context and incoming chunk as a native `(seg_a, seg_b)` pair."""
    goal_clean = " ".join(goal_text.split())
    chunk_clean = " ".join(chunk_text.split())
    if status == "NONE" or not goal_clean:
        return (f"[{status}]", chunk_clean)
    return (f"[{status}] {goal_clean}", chunk_clean)


class SemanticPredictor(Protocol):
    """Dual-head predictor interface implemented by ONNX runtime and test fakes."""

    def predict_split(
        self, open_words: Sequence[str], tail_words: Sequence[str]
    ) -> SplitResult: ...

    def predict_route(self, status: GoalStatus, goal_text: str, chunk_text: str) -> RouteResult: ...

    def close(self) -> None: ...
