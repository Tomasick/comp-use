"""Wire protocol types, SSE parser, and payload builder for local Basalt inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal


class BasaltError(RuntimeError):
    """Basalt rejected a request, returned a stream error, or was unreachable."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class BasaltRequestOptions:
    """Sampling, grammar, and reasoning controls for one `/v1/chat/completions` request."""

    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    effort: str = "off"
    grammar: str | None = None
    reasoning_budget_tokens: int | None = None
    thinking_temperature: float | None = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    penalty_last_n: int = 64
    session_id: str | None = None
    logit_bias: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class PreencodedMedia:
    """Result of eager `POST /v1/vision/encode` pre-encoding into Basalt's `MediaCache`."""

    media_handle: str
    tokens: int
    encode_ms: float | None = None
    fit: tuple[int, int] | None = None


def parse_preencode_response(data: Any) -> PreencodedMedia | None:
    """Validate and decode a JSON response from Basalt `POST /v1/vision/encode`."""
    if not isinstance(data, dict):
        return None
    handle = data.get("media_handle")
    tokens = opt_int(data.get("tokens"))
    if not isinstance(handle, str) or not handle.strip() or tokens is None or tokens <= 0:
        return None
    raw_ms = data.get("encode_ms")
    encode_ms = (
        float(raw_ms) if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) else None
    )
    raw_fit = data.get("fit")
    fit: tuple[int, int] | None = None
    if isinstance(raw_fit, (list, tuple)) and len(raw_fit) == 2:
        fw, fh = opt_int(raw_fit[0]), opt_int(raw_fit[1])
        if fw is not None and fh is not None and fw > 0 and fh > 0:
            fit = (fw, fh)
    return PreencodedMedia(media_handle=handle.strip(), tokens=tokens, encode_ms=encode_ms, fit=fit)


@dataclass(frozen=True, slots=True)
class BasaltDelta:
    """One streamed increment or usage summary from Basalt's OpenAI SSE stream."""

    text: str = ""
    reasoning: str = ""
    finished: bool = False
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    timings: dict[str, Any] | None = None


def parse_sse_line(raw_line: bytes) -> dict[str, Any] | Literal["done"] | None:
    """Parse one raw SSE line into a JSON event dict, `'done'`, or `None` to skip."""
    line = raw_line.strip()
    if not line or not line.startswith(b"data:"):
        return None
    data = line[5:].strip()
    if data == b"[DONE]":
        return "done"
    try:
        event = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BasaltError(f"malformed SSE JSON from Basalt: {exc}") from exc
    if isinstance(event, dict) and "error" in event:
        err = event["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise BasaltError(f"Basalt stream error: {msg}")
    return event if isinstance(event, dict) else None


def _apply_penalties(payload: dict[str, Any], options: BasaltRequestOptions) -> None:
    active = False
    if options.frequency_penalty != 0.0:
        payload["frequency_penalty"] = options.frequency_penalty
        active = True
    if options.presence_penalty != 0.0:
        payload["presence_penalty"] = options.presence_penalty
        active = True
    if options.repetition_penalty != 1.0:
        payload["repetition_penalty"] = options.repetition_penalty
        active = True
    if active and options.penalty_last_n > 0:
        payload["penalty_last_n"] = int(options.penalty_last_n)


def build_chat_payload(
    model: str,
    session_id: str,
    messages: list[dict[str, Any]],
    options: BasaltRequestOptions,
) -> dict[str, Any]:
    """Build an OpenAI-compatible streaming payload with Basalt session pinning fields."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(options.max_tokens),
        "session_id": session_id,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "top_k": options.top_k,
    }
    if options.effort == "off":
        payload["enable_thinking"] = False
        payload["reasoning_effort"] = "none"
    else:
        payload["enable_thinking"] = True
        payload["reasoning_effort"] = options.effort
        if options.thinking_temperature is not None:
            payload["thinking_temperature"] = options.thinking_temperature
        if options.reasoning_budget_tokens is not None and options.reasoning_budget_tokens > 0:
            payload["reasoning_budget_tokens"] = int(options.reasoning_budget_tokens)
    _apply_penalties(payload, options)
    if options.grammar:
        payload["grammar"] = options.grammar
    if options.logit_bias:
        payload["logit_bias"] = dict(options.logit_bias)
    return payload


def opt_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_usage(usage: Any) -> tuple[int | None, int | None, int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None, None, None
    p_tok = opt_int(usage.get("prompt_tokens"))
    c_tok = opt_int(usage.get("completion_tokens"))
    p_det = usage.get("prompt_tokens_details")
    c_det = usage.get("completion_tokens_details")
    cached = opt_int(p_det.get("cached_tokens")) if isinstance(p_det, dict) else None
    reason = opt_int(c_det.get("reasoning_tokens")) if isinstance(c_det, dict) else None
    return p_tok, c_tok, cached, reason


def _parse_choice(choices: Any) -> tuple[str, str, str | None]:
    if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
        return "", "", None
    choice = choices[0]
    delta = choice.get("delta") or {}
    text = str(delta.get("content") or "") if isinstance(delta, dict) else ""
    reasoning = str(delta.get("reasoning_content") or "") if isinstance(delta, dict) else ""
    raw_reason = choice.get("finish_reason")
    return text, reasoning, (str(raw_reason) if raw_reason else None)


def event_to_delta(event: dict[str, Any]) -> BasaltDelta | None:
    """Convert one decoded OpenAI SSE event into a `BasaltDelta` when non-empty."""
    prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens = _parse_usage(
        event.get("usage")
    )
    raw_timings = event.get("timings")
    timings = dict(raw_timings) if isinstance(raw_timings, dict) else None
    text, reasoning, finish_reason = _parse_choice(event.get("choices"))
    has_meta = isinstance(event.get("usage"), dict) or timings is not None
    if not (text or reasoning or finish_reason or has_meta):
        return None
    return BasaltDelta(
        text=text,
        reasoning=reasoning,
        finished=finish_reason is not None,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        timings=timings,
    )
