"""Layer 0 HUD WebSocket v1 event models and JSON serialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

HUD_PROTOCOL_VERSION = 1

HudState = Literal["disconnected", "idle", "listening", "thinking", "acting", "done", "error"]
HudDeltaChannel = Literal["reasoning", "answer"]


@dataclass(frozen=True, slots=True)
class HudStateEvent:
    """High-level agent phase transition."""

    state: HudState
    detail: str = ""
    turn: int = 0
    task: str = ""


@dataclass(frozen=True, slots=True)
class HudVoiceStartEvent:
    """Internal signal emitted when Silero VAD activates speech capture."""


@dataclass(frozen=True, slots=True)
class HudVoiceEndEvent:
    """Internal signal emitted when an utterance ends (even if dropped as noise)."""


@dataclass(frozen=True, slots=True)
class HudVoiceLevelEvent:
    """Live microphone RMS level and VAD probability (0..1)."""

    rms: float
    vad: float


@dataclass(frozen=True, slots=True)
class HudStepEvent:
    """Human-readable description of a single executed RIL action."""

    turn: int
    action_kind: str
    label: str
    raw: str
    cursor_x: float | None = None
    cursor_y: float | None = None
    from_x: float | None = None
    from_y: float | None = None
    scroll_dir: int | None = None


@dataclass(frozen=True, slots=True)
class HudLlmDeltaEvent:
    """Incremental streamed reasoning or answer text chunk."""

    channel: HudDeltaChannel
    delta: str
    reset: bool = False


@dataclass(frozen=True, slots=True)
class HudTaskResultEvent:
    """Terminal task outcome pushed when `AgentSession.run_task()` finishes."""

    status: str
    text: str
    turns: int
    cache_hit_pct: float | None = None


@dataclass(frozen=True, slots=True)
class HudSessionResetEvent:
    """Clears displayed HUD state when the agent session is reset."""


@dataclass(frozen=True, slots=True)
class HudTtsStateEvent:
    """Tracks whether local TTS is actively synthesizing or speaking a reply."""

    speaking: bool


HudEvent = (
    HudStateEvent
    | HudVoiceStartEvent
    | HudVoiceEndEvent
    | HudVoiceLevelEvent
    | HudStepEvent
    | HudLlmDeltaEvent
    | HudTaskResultEvent
    | HudSessionResetEvent
    | HudTtsStateEvent
)


def _step_to_dict(event: HudStepEvent) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": "step",
        "turn": event.turn,
        "action_kind": event.action_kind,
        "label": event.label,
        "raw": event.raw,
    }
    coords = (
        ("cursor_x", event.cursor_x),
        ("cursor_y", event.cursor_y),
        ("from_x", event.from_x),
        ("from_y", event.from_y),
        ("scroll_dir", event.scroll_dir),
    )
    body.update({k: v for k, v in coords if v is not None})
    return body


def event_to_dict(event: HudEvent) -> dict[str, Any]:
    """Serialize a typed HUD event into a WS v1 JSON dictionary."""
    match event:
        case HudStateEvent(state=state, detail=detail, turn=turn, task=task):
            body: dict[str, Any] = {
                "type": "state",
                "state": state,
                "detail": detail,
                "turn": turn,
                "task": task,
            }
        case HudVoiceStartEvent():
            body = {"type": "voice_start"}
        case HudVoiceEndEvent():
            body = {"type": "voice_end"}
        case HudVoiceLevelEvent(rms=rms, vad=vad):
            body = {"type": "voice_level", "rms": rms, "vad": vad}
        case HudStepEvent():
            body = _step_to_dict(event)
        case HudLlmDeltaEvent(channel=channel, delta=delta, reset=reset):
            body = {"type": "llm_delta", "channel": channel, "delta": delta, "reset": reset}
        case HudTaskResultEvent(status=status, text=text, turns=turns, cache_hit_pct=pct):
            body = {
                "type": "task_result",
                "status": status,
                "text": text,
                "turns": turns,
                "cache_hit_pct": pct,
            }
        case HudSessionResetEvent():
            body = {"type": "session_reset"}
        case HudTtsStateEvent(speaking=speaking):
            body = {"type": "tts_state", "speaking": speaking}
    return {"v": HUD_PROTOCOL_VERSION, **body}
