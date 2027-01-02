"""Engine ports, hooks, metrics, and immutable turn artifact models (Layer 2)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame, ExecResult
from core.hud_protocol import HudEvent
from core.trace import TurnTrace, mono_ns
from core.types import LetterboxSpec, MonitorGeometry, RilEvent, RilStep


class DesktopPort(Protocol):
    """Minimal desktop interface implemented by `DesktopBridgeAdapter` and test fakes."""

    def refresh_monitors(self) -> tuple[MonitorGeometry, LetterboxSpec]: ...

    def capture(
        self,
        *,
        force: bool = False,
        probe_only: bool = False,
        encode_cached: bool = False,
        focus: tuple[int, int] | None = None,
        focus_radius: int = 16,
    ) -> CapturedFrame: ...

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult: ...

    def release_all(self) -> None: ...


class InferencePort(Protocol):
    """Minimal inference interface implemented by `BasaltClient` and test fakes."""

    session_id: str

    def new_session(self) -> str: ...

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: TurnTrace | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]: ...


class EngineLogPort(Protocol):
    """Minimal read-only engine log tailer interface."""

    def poll_turn_stats(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class SessionHooks:
    """Optional callbacks for live tracing, HUD streaming, and non-blocking dataset capture."""

    on_frame: Callable[[int, str], None] | None = None
    on_turn_trace: Callable[[dict[str, Any], str], None] | None = None
    on_hud_event: Callable[[HudEvent], None] | None = None
    engine_log: EngineLogPort | None = None
    on_memory_event: Callable[[str], None] | None = None


@dataclass(frozen=True, slots=True)
class TurnMetrics:
    """Telemetry recorded for one model turn."""

    turn_id: int
    frame_changed: bool
    ttft_ms: float | None
    total_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    finish_reason: str | None
    action_text: str
    error: str | None
    collapsed_images: int


@dataclass(frozen=True, slots=True)
class TurnDatasetRecord:
    """One turn's observation, reasoning, action, and outcome for LoRA fine-tuning."""

    turn_id: int
    task: str
    frame_changed: bool
    image_path: str | None
    stamp: str
    reasoning: str
    action_text: str
    executed_steps: tuple[dict[str, Any], ...]
    error: str | None
    finish_reason: str | None
    ttfa_ms: float | None
    user_text: str = ""


@dataclass(frozen=True, slots=True)
class TurnArtifactContext:
    """Typed snapshot passed to `finish_turn_artifacts()` instead of an untyped dict."""

    image_path: str | None
    n_vis_tokens: int
    task: str
    stamp: str
    user_text: str
    gc_stats: dict[str, Any]
    messages: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SessionResult:
    """Final outcome of `AgentSession.run_task()`."""

    status: str
    text: str
    turns: tuple[TurnMetrics, ...]
    traces: tuple[dict[str, Any], ...] = ()
    records: tuple[TurnDatasetRecord, ...] = ()


@dataclass(slots=True)
class TaskAccumulator:
    """Mutable per-task collector for turn metrics, traces, and dataset records."""

    turns: list[TurnMetrics]
    traces: list[dict[str, Any]]
    records: list[TurnDatasetRecord]

    @classmethod
    def empty(cls) -> TaskAccumulator:
        return cls([], [], [])

    def add(self, metrics: TurnMetrics, trace_dict: dict[str, Any], rec: TurnDatasetRecord) -> None:
        self.turns.append(metrics)
        self.traces.append(trace_dict)
        self.records.append(rec)

    def to_result(self, status: str, text: str) -> SessionResult:
        return SessionResult(
            status, text, tuple(self.turns), tuple(self.traces), tuple(self.records)
        )


@dataclass(slots=True)
class StreamState:
    """Mutable accumulator for one streamed model response."""

    raw_text: str = ""
    reasoning: str = ""
    normalized: str = ""
    consumed: int = 0
    error: str | None = None
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    timings: dict[str, Any] | None = None
    finish_reason: str | None = None
    executed_steps: list[dict[str, Any]] | None = None
    last_event: RilEvent | None = None
    last_step: RilStep | None = None
    chain_aborted: bool = False
    note: str = ""
    action_done_ms: float | None = None

    def record_usage(self, delta: BasaltDelta) -> None:
        if delta.prompt_tokens is not None:
            self.prompt_tokens = delta.prompt_tokens
        if delta.completion_tokens is not None:
            self.completion_tokens = delta.completion_tokens
        if delta.cached_tokens is not None:
            self.cached_tokens = delta.cached_tokens
        if delta.reasoning_tokens is not None:
            self.reasoning_tokens = delta.reasoning_tokens
        if delta.timings is not None:
            self.timings = delta.timings
        if delta.finish_reason is not None:
            self.finish_reason = delta.finish_reason

    def to_metrics(self, turn_id: int, total_ms: float) -> TurnMetrics:
        """Build a `TurnMetrics` snapshot from the accumulated stream state."""
        return TurnMetrics(
            turn_id,
            True,
            self.ttft_ms,
            total_ms,
            self.prompt_tokens,
            self.completion_tokens,
            self.cached_tokens,
            self.finish_reason,
            self.normalized,
            self.error,
            0,
        )


def update_held_state(held: list[str], event: RilEvent) -> None:
    """Track held modifier keys and mouse button state across turns."""
    name = event.name
    if name == "keydown":
        held.extend(k for k in (x.lower() for x in event.args) if k not in held)
        return
    if name == "keyup":
        if not event.args:
            held[:] = [k for k in held if k == "mouse button"]
            return
        released = {k.lower() for k in event.args}
        held[:] = [k for k in held if k not in released]
        return
    if name == "mousedown" and "mouse button" not in held:
        held.append("mouse button")
        return
    if name == "mouseup" or name in ("click", "right", "middle", "double", "triple"):
        held[:] = [k for k in held if k != "mouse button"]
        return
    if name in ("done", "fail", "answer"):
        held.clear()


def record_exec_telemetry(exec_res: ExecResult, trace: TurnTrace, st: StreamState) -> None:
    """Merge bridge execution trace spans and step metadata returned by `execute()`."""
    if isinstance(exec_res.trace, dict):
        trace.merge(exec_res.trace)
        trace.marks["exec_done"] = mono_ns()
    if isinstance(exec_res.payload, dict) and st.executed_steps is not None:
        st.executed_steps.append(dict(exec_res.payload))
