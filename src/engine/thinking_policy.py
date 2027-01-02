"""Per-turn dynamic thinking policy for zero-KV-cache-bust sniper retries (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from adapters.basalt_proto import BasaltRequestOptions
from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent
from engine.history_models import HistoryTurn
from engine.loop_guard import LOOP_MIN_STREAK as LOOP_MIN_STREAK
from engine.loop_guard import detect_action_loop
from engine.reasoning import compute_max_tokens

POINTER_CLICK_ACTIONS = frozenset(
    {"click", "right", "middle", "double", "triple", "drag", "mousedown"}
)
LOOP_TEMP_FLOOR = 0.5
LOOP_PRESENCE_PENALTY = 0.5
LOOP_REP_PENALTY = 1.05
LOOP_RECOVERY_BUDGET = 64
GOAL_REMINDER_EVERY = 6
GOAL_REMINDER_MAX_CHARS = 120


class _FrameState(Protocol):
    @property
    def changed(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class ThinkingDecision:
    """Decision on whether to suppress `<think>` for the upcoming turn via `logit_bias`."""

    suppress_thinking: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ThinkingContext:
    """Per-turn context passed to `DynamicThinkingPolicy.build_options()`."""

    pending_text: str
    last_event: RilEvent | None
    frame: _FrameState
    last_error: str | None = None
    loop_hint: str | None = None
    checkpoint_due: bool = False


def _frame_lacks_ui_effect(frame: _FrameState, min_diff_pct: float) -> bool:
    if not frame.changed:
        return True
    roi = getattr(frame, "roi_changed", None)
    if roi is False:
        pct = getattr(frame, "changed_pct", None)
        return pct is None or float(pct) < min_diff_pct
    return False


def is_pointer_no_effect(
    last_event: RilEvent | None,
    frame: _FrameState,
    *,
    min_diff_pct: float = 0.03,
) -> bool:
    """Return True when the last action was a pointer click/drag with no visible UI effect."""
    if last_event is None or last_event.name not in POINTER_CLICK_ACTIONS:
        return False
    return _frame_lacks_ui_effect(frame, min_diff_pct)


def goal_reminder(history: Any, task: str, pending_text: str) -> str | None:
    """Return a compact goal reminder every `GOAL_REMINDER_EVERY` turns or at compaction."""
    clean = " ".join(task.split()).replace('"', "'")[:GOAL_REMINDER_MAX_CHARS]
    if pending_text.strip() or not clean or not history.turns:
        return None
    turns = history.turns
    cur_tid = turns[-1].task_id
    if cur_tid is None:
        same_task = len(turns)
    else:
        same_task = 0
        for turn in reversed(turns):
            if turn.task_id != cur_tid:
                break
            same_task += 1
    near_compact = history.live_image_count() >= history.budget.max_live_images
    return (
        clean if same_task > 0 and (same_task % GOAL_REMINDER_EVERY == 0 or near_compact) else None
    )


def detect_no_effect_loop(turns: Sequence[HistoryTurn], frame_changed: bool) -> str | None:
    """Detect no-effect repeats, noop streaks, periodic cycles, or action saturation."""
    return detect_action_loop(turns, frame_changed)


class DynamicThinkingPolicy:
    """Suppress `<think>` after missed pointer clicks without altering the prompt prefix.

    Structured as a clean per-turn policy so future intent routers (e.g. simple click commands
    vs. complex multi-step tasks) can hook directly into `decide()`.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_sniper_streak: int = 2,
        mode: str = "sniper",
    ) -> None:
        self.enabled = enabled
        self.max_sniper_streak = max(1, max_sniper_streak)
        self.mode = mode if mode in ("sniper", "first_turn_only", "fast") else "sniper"
        self._sniper_streak = 0
        self._no_effect_streak = 0
        self._awaiting_click_effect = False

    @property
    def sniper_streak(self) -> int:
        return self._sniper_streak

    def reset(self) -> None:
        """Clear retry state on task boundaries, new utterances, or session resets."""
        self._sniper_streak = 0
        self._no_effect_streak = 0
        self._awaiting_click_effect = False

    def _enter_sniper(self) -> ThinkingDecision:
        self._awaiting_click_effect = True
        if self._sniper_streak < self.max_sniper_streak:
            self._sniper_streak += 1
            return ThinkingDecision(True, "pointer_miss_retry")
        self._sniper_streak = 0
        return ThinkingDecision(False, "sniper_cap_reset")

    def _decide_aggressive(
        self,
        *,
        pending_text: str,
        last_event: RilEvent | None,
        frame: _FrameState,
        min_diff_pct: float,
        last_error: str | None,
    ) -> ThinkingDecision:
        if self.mode == "first_turn_only" and pending_text.strip():
            self.reset()
            return ThinkingDecision(False, "new_utterance")
        if last_error:
            self._no_effect_streak = 0
            return ThinkingDecision(False, "error_recovery")
        non_noop = last_event is not None and last_event.name != "noop"
        if non_noop and _frame_lacks_ui_effect(frame, min_diff_pct):
            self._no_effect_streak += 1
            if self._no_effect_streak >= 2:
                self._no_effect_streak = 0
                return ThinkingDecision(False, "stuck_recovery")
        elif non_noop:
            self._no_effect_streak = 0
        return ThinkingDecision(True, "fast_mode" if self.mode == "fast" else "routine_followup")

    def _decide_sniper(
        self,
        *,
        pending_text: str,
        last_event: RilEvent | None,
        frame: _FrameState,
        min_diff_pct: float,
    ) -> ThinkingDecision:
        if pending_text.strip():
            self.reset()
            return ThinkingDecision(False, "new_utterance")
        if last_event is not None and last_event.name == "noop" and self._awaiting_click_effect:
            if _frame_lacks_ui_effect(frame, min_diff_pct):
                return self._enter_sniper()
            self.reset()
            return ThinkingDecision(False, "delayed_effect")
        if is_pointer_no_effect(last_event, frame, min_diff_pct=min_diff_pct):
            return self._enter_sniper()
        self.reset()
        return ThinkingDecision(False, "normal")

    def decide(
        self,
        *,
        pending_text: str,
        last_event: RilEvent | None,
        frame: _FrameState,
        min_diff_pct: float = 0.03,
        last_error: str | None = None,
    ) -> ThinkingDecision:
        """Choose whether the next turn should suppress `<think>` via `logit_bias`."""
        if not self.enabled:
            return ThinkingDecision(False, "disabled")
        if self.mode in ("first_turn_only", "fast"):
            return self._decide_aggressive(
                pending_text=pending_text,
                last_event=last_event,
                frame=frame,
                min_diff_pct=min_diff_pct,
                last_error=last_error,
            )
        return self._decide_sniper(
            pending_text=pending_text,
            last_event=last_event,
            frame=frame,
            min_diff_pct=min_diff_pct,
        )

    def loop_hint(self, turns: Sequence[HistoryTurn], frame: _FrameState) -> str | None:
        """Detect a repeated no-effect action across turns without mutating KV history."""
        return detect_no_effect_loop(turns, frame.changed)

    def _effective_sampling(
        self, config: HarnessConfig, ctx: ThinkingContext
    ) -> tuple[ThinkingDecision, float, float, float, bool]:
        if ctx.loop_hint:
            return (
                ThinkingDecision(False, "loop_recovery"),
                max(config.temperature, LOOP_TEMP_FLOOR),
                max(config.presence_penalty, LOOP_PRESENCE_PENALTY),
                max(config.repetition_penalty, LOOP_REP_PENALTY),
                True,
            )
        if (
            self.enabled
            and self.mode == "first_turn_only"
            and ctx.checkpoint_due
            and not ctx.pending_text.strip()
        ):
            self._no_effect_streak = 0
            return (
                ThinkingDecision(False, "goal_checkpoint"),
                config.temperature,
                config.presence_penalty,
                config.repetition_penalty,
                False,
            )
        td = self.decide(
            pending_text=ctx.pending_text,
            last_event=ctx.last_event,
            frame=ctx.frame,
            min_diff_pct=config.min_frame_diff_pct,
            last_error=ctx.last_error,
        )
        return td, config.temperature, config.presence_penalty, config.repetition_penalty, False

    def build_options(
        self,
        config: HarnessConfig,
        grammar: str | None,
        inference: object,
        trace: TurnTrace,
        ctx: ThinkingContext,
    ) -> BasaltRequestOptions:
        """Decide sniper suppression / loop recovery, record trace, and build Basalt options."""
        td, temp, presence, rep, recovering = self._effective_sampling(config, ctx)
        tc_id: Any = getattr(inference, "think_close_token_id", None)
        thinking = config.effort != "off"
        sniper = (
            not recovering
            and td.suppress_thinking
            and thinking
            and grammar is not None
            and isinstance(tc_id, int)
        )
        budget = config.reasoning_budget_tokens if (thinking and not sniper) else None
        if recovering and budget is not None:
            budget = max(budget, LOOP_RECOVERY_BUDGET)
        think_temp = config.thinking_temperature
        same_temp = think_temp is None or abs(think_temp - temp) < 1e-6
        send_think_temp = thinking and not sniper and not same_temp
        eff_budget = budget if budget is not None else config.reasoning_budget_tokens
        opts = BasaltRequestOptions(
            max_tokens=compute_max_tokens(config.effort, eff_budget, suppress_thinking=sniper),
            temperature=temp,
            effort=config.effort,
            grammar=grammar,
            reasoning_budget_tokens=budget,
            thinking_temperature=think_temp if send_think_temp else None,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=presence,
            repetition_penalty=rep,
            penalty_last_n=config.penalty_last_n,
            logit_bias={str(tc_id): 100.0} if sniper else None,
        )
        trace.meta["thinking_suppressed"] = sniper
        trace.meta["thinking_reason"] = td.reason
        trace.meta["loop_recovery"] = recovering
        return opts
