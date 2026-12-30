"""Non-blocking live HUD event emitters for `AgentSession` (Layer 2)."""

from __future__ import annotations

import sys

from adapters.basalt_proto import BasaltDelta
from core.hud_protocol import (
    HudEvent,
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudStateEvent,
    HudStepEvent,
    HudTaskResultEvent,
)
from core.types import LetterboxSpec, RilStep
from engine.hud_format import (
    describe_step,
    extract_message_prefix,
    extract_scroll_dir,
    extract_step_cursor,
    status_label,
)
from engine.ports import SessionHooks, SessionResult


def emit_hud(hooks: SessionHooks, event: HudEvent) -> None:
    """Invoke `hooks.on_hud_event` without ever interrupting or raising inside `AgentSession`."""
    cb = hooks.on_hud_event
    if cb is None:
        return
    try:
        cb(event)
    except Exception as exc:
        print(f"[hud] hook error: {exc}", file=sys.stderr)


def emit_task_start(hooks: SessionHooks, task: str, *, lang: str = "en") -> None:
    """Signal the beginning of a user task."""
    emit_hud(
        hooks,
        HudStateEvent("thinking", detail=status_label("thinking", lang=lang), turn=0, task=task),
    )


def emit_turn_start(hooks: SessionHooks, turn: int, task: str, *, lang: str = "en") -> None:
    """Signal the start of one inference turn."""
    emit_hud(
        hooks,
        HudStateEvent("thinking", detail=status_label("thinking", lang=lang), turn=turn, task=task),
    )


def emit_task_result(hooks: SessionHooks, result: SessionResult) -> None:
    """Signal task completion including aggregate KV-cache hit rate."""
    prompt_tot = sum(t.prompt_tokens or 0 for t in result.turns)
    cached_tot = sum(t.cached_tokens or 0 for t in result.turns)
    pct = round(cached_tot / prompt_tot * 100.0, 1) if prompt_tot else None
    emit_hud(
        hooks,
        HudTaskResultEvent(
            status=result.status,
            text=result.text,
            turns=len(result.turns),
            cache_hit_pct=pct,
        ),
    )


def emit_interrupt(hooks: SessionHooks, reason: str) -> None:
    """Signal an immediate user or barge-in interrupt."""
    emit_hud(hooks, HudTaskResultEvent(status="interrupted", text=reason, turns=0))


def emit_reset(hooks: SessionHooks) -> None:
    """Signal a conversation/KV-cache reset."""
    emit_hud(hooks, HudSessionResetEvent())


_MESSAGE_TAGS = ("«answer!", "«done!", "«fail!")


class TurnHudTracker:
    """Tracks streamed reasoning/answer deltas and RIL actions within one turn."""

    def __init__(self, hooks: SessionHooks, turn: int, *, lang: str = "en") -> None:
        self._hooks = hooks
        self._turn = turn
        self._lang = lang
        self._reasoning_started = False
        self._answer_emitted = ""

    def on_delta(self, delta: BasaltDelta, raw_text: str) -> None:
        """Emit incremental reasoning and message-prefix answer chunks."""
        if delta.reasoning:
            reset = not self._reasoning_started
            self._reasoning_started = True
            emit_hud(
                self._hooks,
                HudLlmDeltaEvent(channel="reasoning", delta=delta.reasoning, reset=reset),
            )
        if not delta.text or not any(tag in raw_text for tag in _MESSAGE_TAGS):
            return
        _kind, prefix = extract_message_prefix(raw_text)
        if len(prefix) <= len(self._answer_emitted):
            return
        chunk = prefix[len(self._answer_emitted) :]
        reset = not self._answer_emitted
        self._answer_emitted = prefix
        emit_hud(self._hooks, HudLlmDeltaEvent(channel="answer", delta=chunk, reset=reset))

    def on_step(
        self,
        step: RilStep,
        raw: str,
        current_pointer: tuple[int, int] | None = None,
        box: LetterboxSpec | None = None,
    ) -> tuple[int, int] | None:
        """Emit a step update with authoritative virtual cursor coords and return new pointer."""
        kind, label = describe_step(step, lang=self._lang)
        cx, cy, fx, fy = extract_step_cursor(step, current_pointer)
        if box is not None and (box.pad_x > 0 or box.pad_y > 0):
            cx, cy = _canvas_norm_to_monitor(cx, cy, box)
            fx, fy = _canvas_norm_to_monitor(fx, fy, box)
        emit_hud(
            self._hooks,
            HudStepEvent(
                turn=self._turn,
                action_kind=kind,
                label=label,
                raw=raw,
                cursor_x=cx,
                cursor_y=cy,
                from_x=fx,
                from_y=fy,
                scroll_dir=extract_scroll_dir(step),
            ),
        )
        if kind not in ("done", "answer", "fail"):
            emit_hud(self._hooks, HudStateEvent("acting", detail=label, turn=self._turn))
        if cx is not None and cy is not None:
            return (round(cx), round(cy))
        return current_pointer


def _canvas_norm_to_monitor(
    mx: float | None, my: float | None, box: LetterboxSpec
) -> tuple[float | None, float | None]:
    if mx is None or my is None:
        return mx, my
    cw = max(1, box.canvas_w - 1)
    ch = max(1, box.canvas_h - 1)
    active_x = min(max((mx / 1000.0) * cw - box.pad_x, 0.0), float(max(1, box.content_w - 1)))
    active_y = min(max((my / 1000.0) * ch - box.pad_y, 0.0), float(max(1, box.content_h - 1)))
    return (
        round(active_x / max(1, box.content_w - 1) * 1000.0, 2),
        round(active_y / max(1, box.content_h - 1) * 1000.0, 2),
    )
