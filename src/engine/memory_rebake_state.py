"""Pure state, policy, and timing helpers for background memory rebake (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass

from core.memory import BakedMemoryState, assemble_system_prompt
from core.memory_distill import DistillPatch, apply_distill_patch
from engine.history import ConversationHistory
from engine.history_models import HistoryTurn

WARMUP_USER_PROMPT = "Ready."
DISTILL_MAX_TOKENS = 2048
TERMINAL_STATUSES = frozenset({"done", "answer", "fail", "interrupted", "max_turns"})


@dataclass(frozen=True, slots=True)
class RebakePolicy:
    """Controls how many tail turns stay live after a Level-3 rebake."""

    keep_recent_turns: int = 0
    fold_kept: bool = False
    fallback_compact: bool = False


DEFAULT_REBAKE_POLICY = RebakePolicy()


@dataclass(frozen=True, slots=True)
class PendingRebake:
    """Cached distiller output awaiting a clean shadow warmup commit."""

    version: int
    candidate: BakedMemoryState
    remaining: tuple[HistoryTurn, ...]
    new_sys: str
    keep_recent_turns: int
    fold_kept: bool

    def matches(self, version: int, policy: RebakePolicy) -> bool:
        """Return True when this cached patch still applies to `(version, policy)`."""
        return (
            self.version == version
            and self.keep_recent_turns == policy.keep_recent_turns
            and self.fold_kept == policy.fold_kept
        )


def build_pending_rebake(
    history: ConversationHistory,
    patch: DistillPatch,
    *,
    now_hhmm: str,
    rollover_count: int,
    policy: RebakePolicy,
    snap_ver: int,
) -> PendingRebake:
    """Materialize a candidate baked memory state and folded tail before warmup."""
    budget = history.budget
    candidate = apply_distill_patch(
        history.baked_memory,
        patch,
        now_hhmm=now_hhmm,
        max_ledger_tokens=budget.max_ledger_tokens,
        max_episodes_tokens=budget.max_baked_memory_tokens,
        drop_oldest_episodes=rollover_count,
    )
    _, kept = history.collect_distill_records(keep_recent_turns=policy.keep_recent_turns)
    remaining = history.fold_turns_shadow(kept) if policy.fold_kept else kept
    new_sys = assemble_system_prompt(history.base_system_prompt, candidate)
    return PendingRebake(
        version=snap_ver,
        candidate=candidate,
        remaining=tuple(remaining),
        new_sys=new_sys,
        keep_recent_turns=policy.keep_recent_turns,
        fold_kept=policy.fold_kept,
    )


def remaining_sleep_ms(target_s: float, idle_since_s: float | None, now_s: float) -> int:
    """Return remaining idle wait in milliseconds without resetting on transient blips."""
    if target_s <= 0:
        return 0
    if idle_since_s is None:
        return int(target_s * 1000)
    elapsed_s = max(0.0, now_s - idle_since_s)
    return max(0, int((target_s - elapsed_s) * 1000))
