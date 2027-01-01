"""Authoritative HUD state store producing WS v1 snapshots and broadcast deltas (Layer 3)."""

from __future__ import annotations

from typing import Any

from core.hud_protocol import (
    HUD_PROTOCOL_VERSION,
    HudEvent,
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudState,
    HudStateEvent,
    HudStepEvent,
    HudTaskResultEvent,
    HudTtsStateEvent,
    HudVoiceEndEvent,
    HudVoiceLevelEvent,
    HudVoiceStartEvent,
    event_to_dict,
)
from engine.hud_format import status_label


class HudStateStore:
    """Authoritative HUD state machine producing WS v1 snapshots and broadcast deltas."""

    def __init__(self, monitor: str, *, show_reasoning: bool = False, language: str = "en") -> None:
        self.monitor = monitor
        self.show_reasoning = show_reasoning
        self.language = language
        self.state: HudState = "idle"
        self.task = ""
        self.step_label = ""
        self.turn = 0
        self.voice_active = False
        self.voice_level = 0.0
        self.tts_speaking = False
        self.reasoning = ""
        self.output_text = ""
        self.detail = ""
        self.result_status: str | None = None
        self.cache_hit_pct: float | None = None
        self.cursor_x: float | None = None
        self.cursor_y: float | None = None
        self.cursor_visible: bool = False

    def snapshot(self) -> dict[str, Any]:
        """Build a full WS v1 `snapshot` payload for newly connected or reconnecting clients."""
        return {
            "v": HUD_PROTOCOL_VERSION,
            "type": "snapshot",
            "state": self.state,
            "monitor": self.monitor,
            "show_reasoning": self.show_reasoning,
            "task": self.task,
            "step_label": self.step_label,
            "turn": self.turn,
            "voice_active": self.voice_active,
            "voice_level": self.voice_level,
            "tts_speaking": self.tts_speaking,
            "reasoning": self.reasoning if self.show_reasoning else "",
            "output_text": self.output_text,
            "detail": self.detail,
            "result_status": self.result_status,
            "cache_hit_pct": self.cache_hit_pct,
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "cursor_visible": self.cursor_visible,
        }

    def _state_msg(self) -> dict[str, Any]:
        return {
            "v": HUD_PROTOCOL_VERSION,
            "type": "state",
            "state": self.state,
            "detail": self.detail,
            "turn": self.turn,
            "task": self.task,
            "voice_active": self.voice_active,
        }

    def _apply_voice(self, event: HudEvent) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        match event:
            case HudVoiceStartEvent():
                self.voice_active = True
                if self.state == "idle":
                    self.state = "listening"
                    self.detail = status_label("listening", lang=self.language)
                out = [self._state_msg()]
            case HudVoiceEndEvent():
                self.voice_active = False
                self.voice_level = 0.0
                if self.state == "listening":
                    self.state = "idle"
                    self.detail = ""
                out = [self._state_msg(), event_to_dict(HudVoiceLevelEvent(0.0, 0.0))]
            case HudVoiceLevelEvent():
                if event.rms == 0.0 or abs(event.rms - self.voice_level) >= 0.05:
                    self.voice_level = event.rms
                    out = [event_to_dict(event)]
            case _:
                out = []
        return out

    def _apply_delta(self, event: HudLlmDeltaEvent) -> list[dict[str, Any]]:
        if event.channel == "reasoning":
            if not self.show_reasoning:
                return []
            self.reasoning = event.delta if event.reset else self.reasoning + event.delta
            return [event_to_dict(event)]
        self.output_text = event.delta if event.reset else self.output_text + event.delta
        return [event_to_dict(event)]

    def _apply_result(self, event: HudTaskResultEvent) -> list[dict[str, Any]]:
        if event.status == "interrupted":
            lower = event.text.lower()
            if "superseded" in lower or "voice correction:" in lower:
                return []
            soft_voice = lower.startswith(("voice confirmed:", "voice pause:"))
            self.state = "idle"
            self.detail = "" if soft_voice else status_label("stopped", lang=self.language)
            self.step_label = ""
            self.result_status = "interrupted"
            self.tts_speaking = False
            self.cursor_x = None
            self.cursor_y = None
            self.cursor_visible = False
            return [self._state_msg()]
        self.state = "done" if event.status in ("done", "answer") else "error"
        self.detail = ""
        if event.text:
            self.output_text = event.text
        self.result_status = event.status
        self.cache_hit_pct = event.cache_hit_pct
        self.cursor_x = None
        self.cursor_y = None
        self.cursor_visible = False
        return [event_to_dict(event)]

    def _reset_fields(self) -> None:
        self.state = "idle"
        self.task = ""
        self.step_label = ""
        self.turn = 0
        self.reasoning = ""
        self.output_text = ""
        self.detail = ""
        self.result_status = None
        self.cache_hit_pct = None
        self.tts_speaking = False
        self.cursor_x = None
        self.cursor_y = None
        self.cursor_visible = False

    def _apply_state(self, event: HudStateEvent) -> list[dict[str, Any]]:
        is_new_task = event.state == "thinking" and event.turn == 0 and bool(event.task)
        if is_new_task:
            self.reasoning = ""
            self.output_text = ""
            self.result_status = None
            self.step_label = ""
            self.cache_hit_pct = None
            self.cursor_x = None
            self.cursor_y = None
            self.cursor_visible = False
        self.state = event.state
        self.detail = event.detail
        self.turn = event.turn
        if event.task:
            self.task = event.task
        return [self._state_msg()]

    def apply(self, event: HudEvent) -> list[dict[str, Any]]:
        """Apply one domain event and return zero or more WS v1 dicts to broadcast."""
        out: list[dict[str, Any]]
        match event:
            case HudVoiceStartEvent() | HudVoiceEndEvent() | HudVoiceLevelEvent():
                out = self._apply_voice(event)
            case HudLlmDeltaEvent():
                out = self._apply_delta(event)
            case HudTaskResultEvent():
                out = self._apply_result(event)
            case HudStepEvent():
                self.turn = event.turn
                self.step_label = event.label
                if event.cursor_x is not None and event.cursor_y is not None:
                    self.cursor_x = event.cursor_x
                    self.cursor_y = event.cursor_y
                    self.cursor_visible = True
                out = [event_to_dict(event)]
            case HudStateEvent():
                out = self._apply_state(event)
            case HudSessionResetEvent():
                self._reset_fields()
                out = [event_to_dict(event)]
            case HudTtsStateEvent():
                self.tts_speaking = event.speaking
                out = [event_to_dict(event)]
        return out
