"""Per-turn dynamic thinking policy for zero-KV-cache-bust sniper retries (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from adapters.basalt_proto import BasaltRequestOptions
from core.trace import TurnTrace
from core.types import HarnessConfig, RilEvent

POINTER_CLICK_ACTIONS = frozenset(
    {"click", "right", "middle", "double", "triple", "drag", "mousedown"}
)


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


class DynamicThinkingPolicy:
    """Suppress `<think>` after missed pointer clicks without altering the prompt prefix.

    Structured as a clean per-turn policy so future intent routers (e.g. simple click commands
    vs. complex multi-step tasks) can hook directly into `decide()`.
    """

    def __init__(self, *, enabled: bool = True, max_sniper_streak: int = 2) -> None:
        self.enabled = enabled
        self.max_sniper_streak = max(1, max_sniper_streak)
        self._sniper_streak = 0
        self._awaiting_click_effect = False

    @property
    def sniper_streak(self) -> int:
        return self._sniper_streak

    def reset(self) -> None:
        """Clear retry state on task boundaries, new utterances, or session resets."""
        self._sniper_streak = 0
        self._awaiting_click_effect = False

    def _enter_sniper(self) -> ThinkingDecision:
        self._awaiting_click_effect = True
        if self._sniper_streak < self.max_sniper_streak:
            self._sniper_streak += 1
            return ThinkingDecision(True, "pointer_miss_retry")
        self._sniper_streak = 0
        return ThinkingDecision(False, "sniper_cap_reset")

    def decide(
        self,
        *,
        pending_text: str,
        last_event: RilEvent | None,
        frame: _FrameState,
        min_diff_pct: float = 0.03,
    ) -> ThinkingDecision:
        """Choose whether the next turn should suppress `<think>` via `logit_bias`."""
        if not self.enabled:
            return ThinkingDecision(False, "disabled")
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

    def build_options(
        self,
        config: HarnessConfig,
        grammar: str | None,
        inference: object,
        trace: TurnTrace,
        ctx: ThinkingContext,
    ) -> BasaltRequestOptions:
        """Decide sniper suppression, record trace metadata, and build Basalt options."""
        td = self.decide(
            pending_text=ctx.pending_text,
            last_event=ctx.last_event,
            frame=ctx.frame,
            min_diff_pct=config.min_frame_diff_pct,
        )
        tc_id: Any = getattr(inference, "think_close_token_id", None)
        thinking = config.effort != "off"
        sniper = (
            td.suppress_thinking and thinking and grammar is not None and isinstance(tc_id, int)
        )
        opts = BasaltRequestOptions(
            max_tokens=256 if (not thinking or sniper) else 1024,
            temperature=config.temperature,
            effort=config.effort,
            grammar=grammar,
            reasoning_budget_tokens=config.reasoning_budget_tokens if thinking else None,
            thinking_temperature=config.thinking_temperature if thinking else None,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            repetition_penalty=config.repetition_penalty,
            penalty_last_n=config.penalty_last_n,
            logit_bias={str(tc_id): 100.0} if sniper else None,
        )
        trace.meta["thinking_suppressed"] = sniper
        trace.meta["thinking_reason"] = td.reason
        return opts
