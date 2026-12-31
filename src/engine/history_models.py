"""History data models, budget policy, and token estimators (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from core.memory import TaskTurnRecord
from engine.reasoning import estimate_tokens

type ImageTier = Literal["full", "thumb", "collapsed"]

COLLAPSED_PLACEHOLDER = "This screenshot has been collapsed."
SCREEN_UNCHANGED_MARKER = "Screen unchanged since last frame."
_PASSIVE_VERBS = ("«noop!", "«done!", "«answer!", "«fail!")
DEFAULT_IMAGE_TOKENS = 1296  # 1536x864 (48x27) Qwen4 ViT token footprint
DEFAULT_THUMB_TOKENS = 144  # 512x288 (16x9) Qwen4 ViT token footprint
COLLAPSED_TOKENS = 12
SHM_RING_LIMIT = 96
SYSTEM_OVERHEAD = 16
TURN_OVERHEAD = 24


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    """One completed user-observation + assistant-action turn."""

    image_path: str | None
    user_text: str
    stamp: str
    reply: str
    image_tokens: int = DEFAULT_IMAGE_TOKENS
    collapsed: bool = False
    reasoning: str = ""
    reasoning_tokens: int = 0
    timestamp_hhmm: str = ""
    interrupted: bool = False
    note: str = ""
    error: str | None = None
    task_id: int | None = None
    thumb_path: str | None = None
    thumb_tokens: int = DEFAULT_THUMB_TOKENS
    image_tier: ImageTier = "full"


@dataclass(frozen=True, slots=True)
class HistoryBudget:
    """Thresholds controlling rare batch compaction to preserve prefix cache hits."""

    max_context: int = 12288
    reserve_tokens: int = 2048
    max_live_images: int = 10
    keep_recent_images: int = 2
    max_thumb_images: int = 12
    keep_full_reasoning_turns: int = 2
    target_low_tokens: int = 2400
    max_archive_text_tokens: int = 2200
    idle_compact_images: int = 7
    hot_tail_rebake_tokens: int = 4500
    max_ledger_tokens: int = 1800
    max_baked_memory_tokens: int = 10000
    rebake_min_turns: int = 15
    rebake_min_tokens: int = 3500
    rebake_min_tasks: int = 2
    hard_rebake_turns: int = 30
    hard_rebake_tokens: int = 12000
    emergency_context_ratio: float = 0.70

    @property
    def soft_limit(self) -> int:
        return self.max_context - self.reserve_tokens

    @classmethod
    def for_context(cls, max_context: int) -> HistoryBudget:
        """Scale image, Hot Tail, and baked memory budgets with context size."""
        if max_context >= 32768:
            baked = 18000 if max_context >= 49152 else 10000
            return cls(
                max_context=max_context,
                max_live_images=10,
                keep_recent_images=2,
                max_thumb_images=12,
                keep_full_reasoning_turns=2,
                target_low_tokens=5000,
                max_archive_text_tokens=6000,
                idle_compact_images=7,
                hot_tail_rebake_tokens=4500,
                max_baked_memory_tokens=baked,
            )
        if max_context >= 16384:
            return cls(
                max_context=max_context,
                max_live_images=10,
                keep_recent_images=2,
                max_thumb_images=8,
                keep_full_reasoning_turns=2,
                target_low_tokens=3500,
                max_archive_text_tokens=4500,
                idle_compact_images=7,
                hot_tail_rebake_tokens=3500,
                max_baked_memory_tokens=6000,
            )
        return cls(
            max_context=max_context,
            max_live_images=6,
            keep_recent_images=1,
            max_thumb_images=4,
            keep_full_reasoning_turns=2,
            idle_compact_images=4,
            target_low_tokens=2400,
            max_archive_text_tokens=3000,
            hot_tail_rebake_tokens=2500,
            max_baked_memory_tokens=3000,
        )

    def __post_init__(self) -> None:
        if not (0 <= self.keep_recent_images < self.max_live_images < SHM_RING_LIMIT):
            raise ValueError(
                f"must satisfy 0 <= keep_recent_images < max_live_images < {SHM_RING_LIMIT} "
                f"(got {self.keep_recent_images}, {self.max_live_images})"
            )
        if self.idle_compact_images <= 0:
            raise ValueError(f"idle_compact_images must be > 0 (got {self.idle_compact_images})")
        if self.max_context <= self.reserve_tokens:
            raise ValueError(
                f"max_context ({self.max_context}) must exceed "
                f"reserve_tokens ({self.reserve_tokens})"
            )
        if self.keep_full_reasoning_turns < 0:
            raise ValueError("keep_full_reasoning_turns must be >= 0")
        if self.target_low_tokens <= 0 or self.max_archive_text_tokens <= 0:
            raise ValueError("target_low_tokens and max_archive_text_tokens must be positive")
        if (
            self.hot_tail_rebake_tokens <= 0
            or self.max_ledger_tokens <= 0
            or self.max_baked_memory_tokens <= 0
        ):
            raise ValueError("memory rebake budgets must be positive")


def effective_image_tier(turn: HistoryTurn) -> ImageTier:
    """Resolve the active rendering tier, keeping legacy `collapsed=True` authoritative."""
    if turn.image_path is None or turn.collapsed or turn.image_tier == "collapsed":
        return "collapsed"
    if turn.image_tier == "thumb":
        return "thumb" if turn.thumb_path is not None else "collapsed"
    return "full"


def resolve_turn_image(turn: HistoryTurn) -> tuple[str | None, bool]:
    """Return `(image_url, collapsed)` for rendering a committed `HistoryTurn`."""
    if turn.image_path is None:
        return None, False
    tier = effective_image_tier(turn)
    if tier == "full":
        return turn.image_path, False
    if tier == "thumb":
        return turn.thumb_path, False
    return turn.image_path, True


def turn_image_tokens(turn: HistoryTurn) -> int:
    """Return the token footprint of a turn's image at its active tier."""
    if turn.image_path is None:
        return 0
    tier = effective_image_tier(turn)
    if tier == "full":
        return turn.image_tokens
    if tier == "thumb":
        return turn.thumb_tokens
    return COLLAPSED_TOKENS


def format_user_message(
    image_path: str | None,
    collapsed: bool,
    text: str,
    stamp: str,
) -> dict[str, Any]:
    """Render one user turn message with optional image path or collapsed placeholder."""
    lines = [part for part in (stamp, text) if part]
    combined = "\n".join(lines)
    if image_path is None:
        return {"role": "user", "content": combined}
    if collapsed:
        parts = [COLLAPSED_PLACEHOLDER, *lines]
        return {"role": "user", "content": "\n".join(parts)}
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image_path}}]
    if combined:
        content.append({"type": "text", "text": combined})
    return {"role": "user", "content": content}


def estimate_turn_tokens(turn: HistoryTurn) -> int:
    """Conservatively estimate prompt token footprint for one archived turn."""
    reasoning_tok = (
        turn.reasoning_tokens if turn.reasoning_tokens > 0 else estimate_tokens(turn.reasoning)
    )
    text_tokens = (
        estimate_tokens(turn.user_text)
        + estimate_tokens(turn.stamp)
        + estimate_tokens(turn.reply)
        + reasoning_tok
    )
    return text_tokens + turn_image_tokens(turn) + TURN_OVERHEAD


def estimate_pending_tokens(
    has_image: bool, text: str, stamp: str, image_tokens: int = DEFAULT_IMAGE_TOKENS
) -> int:
    """Estimate token cost of the upcoming pending user observation."""
    if not has_image and not text and not stamp:
        return 0
    img_cost = image_tokens if has_image else 0
    return img_cost + estimate_tokens(text) + estimate_tokens(stamp) + TURN_OVERHEAD


def turn_had_no_effect(turn: HistoryTurn, next_turn: HistoryTurn | None) -> bool:
    """Return True when the following frame reported no screen change after an active action."""
    if next_turn is None or SCREEN_UNCHANGED_MARKER not in next_turn.stamp:
        return False
    return not turn.reply.strip().startswith(_PASSIVE_VERBS)


def turn_to_record(turn: HistoryTurn, *, no_effect: bool = False) -> TaskTurnRecord:
    """Convert a `HistoryTurn` into a lightweight `TaskTurnRecord` without image or `<think>`."""
    return TaskTurnRecord(
        user_text=turn.user_text,
        reply=turn.reply,
        timestamp_hhmm=turn.timestamp_hhmm,
        error=turn.error,
        interrupted=turn.interrupted,
        note=turn.note,
        no_effect=no_effect,
        task_id=turn.task_id,
    )


def turns_to_records(
    turns: Sequence[HistoryTurn], *, next_turn: HistoryTurn | None = None
) -> list[TaskTurnRecord]:
    """Convert a sequence of turns into `TaskTurnRecord`s with `no_effect` detection."""
    out: list[TaskTurnRecord] = []
    count = len(turns)
    for i, turn in enumerate(turns):
        nxt = turns[i + 1] if i + 1 < count else next_turn
        out.append(turn_to_record(turn, no_effect=turn_had_no_effect(turn, nxt)))
    return out


def evict_turn_to_record(turns: Sequence[HistoryTurn], idx: int) -> TaskTurnRecord:
    """Convert an evicted turn at `idx` into a `TaskTurnRecord` inspecting `turns[idx + 1]`."""
    nxt = turns[idx + 1] if idx + 1 < len(turns) else None
    return turn_to_record(turns[idx], no_effect=turn_had_no_effect(turns[idx], nxt))


def estimate_record_tokens(rec: TaskTurnRecord) -> int:
    """Estimate text token cost of a distilled `TaskTurnRecord`."""
    return (
        estimate_tokens(rec.user_text)
        + estimate_tokens(rec.reply)
        + estimate_tokens(rec.note)
        + TURN_OVERHEAD
    )


def fold_turns_shadow(turns: Sequence[HistoryTurn]) -> list[HistoryTurn]:
    """Return a shadow copy folding every turn without images or `<think>`."""
    return [
        replace(
            t,
            collapsed=True if t.image_path is not None else t.collapsed,
            image_tier="collapsed" if t.image_path is not None else t.image_tier,
            reasoning="",
            reasoning_tokens=0,
        )
        for t in turns
    ]


def fold_reasoning_shadow(turns: Sequence[HistoryTurn]) -> list[HistoryTurn]:
    """Return a shadow copy wiping `<think>` from every turn while keeping images."""
    return [replace(t, reasoning="", reasoning_tokens=0) for t in turns]
