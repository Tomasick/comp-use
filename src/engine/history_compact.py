"""Pure 3-tier image compaction (`full -> thumb -> collapsed`) and eviction helpers (Layer 2)."""

from __future__ import annotations

from dataclasses import replace

from core.memory import TaskTurnRecord
from engine.history_models import (
    COLLAPSED_TOKENS,
    HistoryTurn,
    effective_image_tier,
    estimate_turn_tokens,
    evict_turn_to_record,
    turn_image_tokens,
)
from engine.reasoning import estimate_tokens


def count_live_full_images(turns: list[HistoryTurn]) -> int:
    """Count turns currently rendered at full resolution."""
    return sum(1 for t in turns if t.image_path is not None and effective_image_tier(t) == "full")


def count_thumb_images(turns: list[HistoryTurn]) -> int:
    """Count turns currently rendered as history thumbnails."""
    return sum(1 for t in turns if t.image_path is not None and effective_image_tier(t) == "thumb")


def live_image_tokens(turns: list[HistoryTurn]) -> int:
    """Sum image tokens across non-collapsed `full` and `thumb` turns."""
    return sum(
        turn_image_tokens(t)
        for t in turns
        if t.image_path is not None and effective_image_tier(t) != "collapsed"
    )


def downgrade_full_images(turns: list[HistoryTurn], keep_recent: int) -> tuple[int, int]:
    """Downgrade oldest full-resolution turns to `thumb` (or `collapsed` when no thumb exists)."""
    live_indices = [
        i
        for i, t in enumerate(turns)
        if t.image_path is not None and effective_image_tier(t) == "full"
    ]
    drop_count = len(live_indices) - keep_recent
    if drop_count <= 0:
        return 0, 0
    saved_tokens = 0
    for idx in live_indices[:drop_count]:
        turn = turns[idx]
        if turn.thumb_path is not None:
            saved_tokens += max(0, turn.image_tokens - turn.thumb_tokens)
            turns[idx] = replace(turn, collapsed=False, image_tier="thumb")
        else:
            saved_tokens += max(0, turn.image_tokens - COLLAPSED_TOKENS)
            turns[idx] = replace(turn, collapsed=True, image_tier="collapsed")
    return drop_count, saved_tokens


def collapse_excess_thumbs(turns: list[HistoryTurn], max_thumbs: int) -> tuple[int, int]:
    """Collapse oldest thumbnail turns beyond `max_thumbs` into collapsed placeholders."""
    thumb_indices = [
        i
        for i, t in enumerate(turns)
        if t.image_path is not None and effective_image_tier(t) == "thumb"
    ]
    drop_count = len(thumb_indices) - max(0, max_thumbs)
    if drop_count <= 0:
        return 0, 0
    saved_tokens = 0
    for idx in thumb_indices[:drop_count]:
        turn = turns[idx]
        saved_tokens += max(0, turn.thumb_tokens - COLLAPSED_TOKENS)
        turns[idx] = replace(turn, collapsed=True, image_tier="collapsed")
    return drop_count, saved_tokens


def collapse_thumbs_for_budget(turns: list[HistoryTurn], excess_tokens: int) -> tuple[int, int]:
    """Collapse remaining thumbnails oldest-first until `excess_tokens` is reclaimed."""
    if excess_tokens <= 0:
        return 0, 0
    saved_tokens = 0
    collapsed_count = 0
    for idx, turn in enumerate(turns):
        if saved_tokens >= excess_tokens:
            break
        if turn.image_path is None or effective_image_tier(turn) != "thumb":
            continue
        saved_tokens += max(0, turn.thumb_tokens - COLLAPSED_TOKENS)
        turns[idx] = replace(turn, collapsed=True, image_tier="collapsed")
        collapsed_count += 1
    return collapsed_count, saved_tokens


def clear_old_reasoning(turns: list[HistoryTurn], keep_recent: int) -> tuple[int, int]:
    """Wipe raw `<think>` text from turns older than the newest `keep_recent`."""
    cutoff = max(0, len(turns) - keep_recent)
    saved_tokens = cleared_count = 0
    for idx in range(cutoff):
        turn = turns[idx]
        if not turn.reasoning:
            continue
        old_tok = (
            turn.reasoning_tokens if turn.reasoning_tokens > 0 else estimate_tokens(turn.reasoning)
        )
        turns[idx] = replace(turn, reasoning="", reasoning_tokens=0)
        saved_tokens += max(0, old_tok)
        cleared_count += 1
    return cleared_count, saved_tokens


def evict_turns_for_budget(
    turns: list[HistoryTurn],
    pending_distill: list[TaskTurnRecord],
    turns_target: int,
    turns_hard: int,
    floor: int,
) -> bool:
    """Evict oldest low-value turns into `pending_distill` until token budgets are met."""
    removed = False
    idx = 0
    while sum(estimate_turn_tokens(t) for t in turns) > turns_target and len(turns) > floor:
        if idx >= len(turns) - floor:
            break
        if turns[idx].user_text:
            idx += 1
            continue
        pending_distill.append(evict_turn_to_record(turns, idx))
        del turns[idx]
        removed = True
    while sum(estimate_turn_tokens(t) for t in turns) > turns_hard and len(turns) > floor:
        drop_idx = 1 if turns[0].user_text and len(turns) > floor + 1 else 0
        pending_distill.append(evict_turn_to_record(turns, drop_idx))
        del turns[drop_idx]
        removed = True
    return removed
