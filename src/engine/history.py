"""Append-only conversation history optimized for Basalt KV-cache and image-cache."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from core.memory import (
    BakedMemoryState,
    TaskTurnRecord,
    assemble_system_prompt,
    render_session_memory,
)
from engine.history_models import (
    COLLAPSED_TOKENS,
    DEFAULT_IMAGE_TOKENS,
    SYSTEM_OVERHEAD,
    HistoryBudget,
    HistoryTurn,
    estimate_pending_tokens,
    estimate_record_tokens,
    estimate_turn_tokens,
    evict_turn_to_record,
    fold_reasoning_shadow,
    fold_turns_shadow,
    format_user_message,
    turns_to_records,
)
from engine.reasoning import estimate_tokens


class ConversationHistory:
    """Maintains Zone 0 + baked memory + Hot Tail + live buffer with versioned commits."""

    def __init__(self, system_prompt: str, budget: HistoryBudget | None = None) -> None:
        self.base_system_prompt = system_prompt
        self.baked_memory = BakedMemoryState()
        self.budget = budget or HistoryBudget()
        self.turns: list[HistoryTurn] = []
        self.pending_distill: list[TaskTurnRecord] = []
        self.completed_tasks_since_rebake: int = 0
        self.version: int = 0
        self._known_tokens: int | None = None

    @property
    def system_prompt(self) -> str:
        """Assemble Zone 0 + baked `<session_memory>` + `[PRIORITY ANCHOR]`."""
        return assemble_system_prompt(self.base_system_prompt, self.baked_memory)

    def append(self, turn: HistoryTurn) -> None:
        self.turns.append(turn)
        self.version += 1
        if self._known_tokens is not None:
            self._known_tokens += estimate_turn_tokens(turn)

    def record_prompt_tokens(
        self, prompt_tokens: int | None, reply: str = "", reasoning_tokens: int = 0
    ) -> None:
        """Record actual Basalt prompt token count so estimates never lag Cyrillic/templates."""
        if prompt_tokens is not None and prompt_tokens > 0:
            self._known_tokens = (
                prompt_tokens + estimate_tokens(reply) + max(0, reasoning_tokens) + 12
            )

    def clear(self) -> None:
        self.turns.clear()
        self.pending_distill.clear()
        self.completed_tasks_since_rebake = 0
        self.baked_memory = BakedMemoryState()
        self._known_tokens = None
        self.version += 1

    def mark_task_completed(self) -> None:
        """Increment the count of finished tasks awaiting a Level-3 rebake."""
        self.completed_tasks_since_rebake += 1

    def live_image_count(self) -> int:
        return sum(1 for t in self.turns if t.image_path is not None and not t.collapsed)

    def has_unfolded_reasoning(self) -> bool:
        """Return True if any turn still carries raw `<think>` text."""
        return any(bool(t.reasoning) for t in self.turns)

    def baked_memory_tokens(self) -> int:
        """Estimate token footprint of Zones 1+2 currently baked into `system_prompt`."""
        return estimate_tokens(render_session_memory(self.baked_memory))

    def needs_epoch_rollover(self) -> bool:
        """Return True when baked `<session_memory>` reached its cap and can be rolled over."""
        return (
            self.baked_memory_tokens() >= self.budget.max_baked_memory_tokens
            and len(self.baked_memory.episodes) >= 2
        )

    @staticmethod
    def fold_turns_shadow(turns: Sequence[HistoryTurn]) -> list[HistoryTurn]:
        return fold_turns_shadow(turns)

    @staticmethod
    def fold_reasoning_shadow(turns: Sequence[HistoryTurn]) -> list[HistoryTurn]:
        return fold_reasoning_shadow(turns)

    def distill_backlog_stats(self) -> tuple[int, int, int]:
        """Return `(turns, text_tokens, completed_tasks)` across `pending_distill + turns`."""
        folded = self.fold_turns_shadow(self.turns)
        tok = sum(estimate_record_tokens(r) for r in self.pending_distill) + sum(
            estimate_turn_tokens(t) for t in folded
        )
        return len(self.pending_distill) + len(self.turns), tok, self.completed_tasks_since_rebake

    def meets_soft_rebake_threshold(self) -> bool:
        """Return True when Level-3A soft idle rebake has enough accumulated material."""
        if self.needs_epoch_rollover():
            return True
        turns, text_tok, tasks = self.distill_backlog_stats()
        b = self.budget
        return (
            turns >= b.rebake_min_turns
            or text_tok >= b.rebake_min_tokens
            or tasks >= b.rebake_min_tasks
        )

    def needs_hard_rebake(self) -> bool:
        """Return True when Level-3B long-run threshold requires a rebake at task boundary."""
        turns, text_tok, _ = self.distill_backlog_stats()
        return turns >= self.budget.hard_rebake_turns or text_tok >= self.budget.hard_rebake_tokens

    def needs_emergency_rebake(self) -> bool:
        """Return True when active context reaches the emergency ratio (default ~70%)."""
        limit = int(self.budget.max_context * self.budget.emergency_context_ratio)
        return self._current_tokens() >= limit

    def collect_distill_records(
        self, keep_recent_turns: int = 0
    ) -> tuple[list[TaskTurnRecord], list[HistoryTurn]]:
        """Gather `pending_distill + turns[:-keep]` for distillation and return kept turns."""
        keep = max(0, keep_recent_turns)
        cutoff = max(0, len(self.turns) - keep) if keep else len(self.turns)
        distill_turns, kept = self.turns[:cutoff], (list(self.turns[cutoff:]) if keep else [])
        nxt = kept[0] if kept else None
        return [*self.pending_distill, *turns_to_records(distill_turns, next_turn=nxt)], kept

    def commit_idle_compact(self, expected_version: int, folded_turns: list[HistoryTurn]) -> bool:
        """Atomically commit a shadow idle fold when no turn modified history."""
        if self.version != expected_version:
            return False
        self.turns = folded_turns
        self._known_tokens = None
        self.version += 1
        return True

    def commit_rebake(
        self,
        expected_version: int,
        new_baked: BakedMemoryState,
        remaining_turns: list[HistoryTurn],
    ) -> bool:
        """Atomically swap baked `<session_memory>`, clear `pending_distill`, and update turns."""
        if self.version != expected_version:
            return False
        self.baked_memory = new_baked
        self.turns = remaining_turns
        self.pending_distill.clear()
        self.completed_tasks_since_rebake = 0
        self._known_tokens = None
        self.version += 1
        return True

    def _system_tokens(self) -> int:
        return estimate_tokens(self.system_prompt) + SYSTEM_OVERHEAD

    def _turns_tokens(self) -> int:
        return sum(estimate_turn_tokens(t) for t in self.turns)

    def estimated_tokens(self) -> int:
        return self._system_tokens() + self._turns_tokens()

    def _current_tokens(self) -> int:
        return self._known_tokens if self._known_tokens is not None else self.estimated_tokens()

    def maybe_compact(
        self,
        *,
        pending_image: bool = False,
        pending_text: str = "",
        pending_stamp: str = "",
        pending_image_tokens: int = DEFAULT_IMAGE_TOKENS,
    ) -> int:
        """Level-1 synchronized epochal compaction: collapse images and wipe old `<think>`."""
        soft_limit = self.budget.soft_limit
        min_runway = min(7 * DEFAULT_IMAGE_TOKENS, max(DEFAULT_IMAGE_TOKENS, soft_limit // 2))
        pending_tokens = estimate_pending_tokens(
            pending_image, pending_text, pending_stamp, pending_image_tokens
        )
        if self.live_image_count() < self.budget.max_live_images and (
            self._current_tokens() + pending_tokens <= soft_limit
        ):
            return 0

        effective_keep = (
            self.budget.keep_recent_images
            if pending_image
            else max(1, self.budget.keep_recent_images)
        )
        collapsed = self._collapse_oldest_images(effective_keep)
        cleared = self._clear_old_reasoning(self.budget.keep_full_reasoning_turns)
        changed = collapsed > 0 or cleared > 0
        if not self._has_compaction_headroom(pending_tokens, soft_limit, min_runway):
            evicted = self._evict_for_budget(pending_tokens, soft_limit, min_runway, effective_keep)
            changed = evicted or changed
        if changed:
            self.version += 1
        return collapsed

    def _live_image_tokens(self) -> int:
        return sum(
            t.image_tokens for t in self.turns if t.image_path is not None and not t.collapsed
        )

    def _has_compaction_headroom(
        self, pending_tokens: int, soft_limit: int, min_runway: int
    ) -> bool:
        archive_tok = self._turns_tokens() - self._live_image_tokens()
        return (
            archive_tok <= self.budget.target_low_tokens
            and archive_tok <= self.budget.max_archive_text_tokens
            and self._current_tokens() + pending_tokens <= soft_limit - min_runway
        )

    def _collapse_oldest_images(self, keep_recent: int) -> int:
        live_indices = [
            i for i, t in enumerate(self.turns) if t.image_path is not None and not t.collapsed
        ]
        drop_count = len(live_indices) - keep_recent
        if drop_count <= 0:
            return 0
        saved_tokens = 0
        for idx in live_indices[:drop_count]:
            saved_tokens += max(0, self.turns[idx].image_tokens - COLLAPSED_TOKENS)
            self.turns[idx] = replace(self.turns[idx], collapsed=True)
        if self._known_tokens is not None:
            self._known_tokens = max(0, self._known_tokens - saved_tokens)
        return drop_count

    def _clear_old_reasoning(self, keep_recent: int) -> int:
        cutoff = max(0, len(self.turns) - keep_recent)
        saved_tokens = cleared_count = 0
        for idx in range(cutoff):
            turn = self.turns[idx]
            if not turn.reasoning:
                continue
            old_tok = (
                turn.reasoning_tokens
                if turn.reasoning_tokens > 0
                else estimate_tokens(turn.reasoning)
            )
            self.turns[idx] = replace(turn, reasoning="", reasoning_tokens=0)
            saved_tokens += max(0, old_tok)
            cleared_count += 1
        if self._known_tokens is not None and saved_tokens > 0:
            self._known_tokens = max(0, self._known_tokens - saved_tokens)
        return cleared_count

    def _evict_for_budget(
        self, pending_tokens: int, soft_limit: int, min_runway: int, keep_images: int
    ) -> bool:
        sys_tok = self._system_tokens()
        turns_target = min(
            self.budget.target_low_tokens + self._live_image_tokens(),
            self.budget.max_archive_text_tokens + self._live_image_tokens(),
            max(0, soft_limit - min_runway - pending_tokens - sys_tok),
        )
        turns_hard = min(
            self.budget.max_archive_text_tokens + self._live_image_tokens(),
            max(0, soft_limit - pending_tokens - sys_tok),
        )
        floor = max(self.budget.keep_full_reasoning_turns, keep_images)
        removed = False
        idx = 0
        while self._turns_tokens() > turns_target and len(self.turns) > floor:
            if idx >= len(self.turns) - floor:
                break
            if self.turns[idx].user_text:
                idx += 1
                continue
            self.pending_distill.append(evict_turn_to_record(self.turns, idx))
            del self.turns[idx]
            removed = True
        while self._turns_tokens() > turns_hard and len(self.turns) > floor:
            drop_idx = 1 if self.turns[0].user_text and len(self.turns) > floor + 1 else 0
            self.pending_distill.append(evict_turn_to_record(self.turns, drop_idx))
            del self.turns[drop_idx]
            removed = True
        if removed:
            self._known_tokens = None
        return removed

    @staticmethod
    def build_messages_for(
        system_prompt: str,
        turns: Sequence[HistoryTurn],
        *,
        trailing_user: str | None = None,
    ) -> list[dict[str, Any]]:
        """Render OpenAI chat messages for an arbitrary system prompt and turn sequence."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for turn in turns:
            messages.append(
                format_user_message(turn.image_path, turn.collapsed, turn.user_text, turn.stamp)
            )
            if turn.reply:
                msg: dict[str, Any] = {"role": "assistant", "content": turn.reply}
                if turn.reasoning:
                    msg["reasoning_content"] = turn.reasoning
                messages.append(msg)
        if trailing_user is not None:
            messages.append({"role": "user", "content": trailing_user})
        return messages

    def build_messages(
        self,
        *,
        pending_image: str | None = None,
        pending_text: str = "",
        pending_stamp: str = "",
    ) -> list[dict[str, Any]]:
        """Render OpenAI chat messages preserving identical prefixes for prior turns."""
        messages = self.build_messages_for(self.system_prompt, self.turns)
        if pending_image is not None or pending_text or pending_stamp:
            messages.append(format_user_message(pending_image, False, pending_text, pending_stamp))
        return messages
