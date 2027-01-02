"""Per-turn trace finalization and prefix hashing (Layer 2)."""

from __future__ import annotations

import hashlib
from typing import Any

from core.trace import TurnTrace, format_live_trace, summarize_turn
from engine.ports import (
    SessionHooks,
    StreamState,
    TurnArtifactContext,
    TurnDatasetRecord,
    TurnMetrics,
)
from engine.reasoning import BASALT_WRAP_UP


def _hash_content(hasher: Any, content: Any) -> None:
    if isinstance(content, str):
        hasher.update(content.encode("utf-8"))
        hasher.update(b"\0")
        return
    if not isinstance(content, list):
        return
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = str(part.get("type") or "")
        hasher.update(kind.encode("utf-8"))
        hasher.update(b":")
        if kind == "text":
            hasher.update(str(part.get("text") or "").encode("utf-8"))
        elif kind == "image_url":
            img = part.get("image_url")
            url = img.get("url") if isinstance(img, dict) else ""
            hasher.update(str(url or "").encode("utf-8"))
        hasher.update(b"\0")


def compute_prefix_hash(messages: list[dict[str, Any]]) -> str:
    """Hash the conversation prefix prior to the newest message without re-encoding JSON."""
    prefix = messages[:-1] if len(messages) > 1 else messages
    hasher = hashlib.sha256()
    for msg in prefix:
        hasher.update(str(msg.get("role") or "").encode("utf-8"))
        hasher.update(b"\1")
        _hash_content(hasher, msg.get("content"))
        rc = msg.get("reasoning_content")
        if isinstance(rc, str) and rc:
            hasher.update(b"\2")
            hasher.update(rc.encode("utf-8"))
        hasher.update(b"\3")
    return hasher.hexdigest()[:16]


def finalize_turn_trace(
    trace: TurnTrace,
    *,
    timings: dict[str, Any] | None,
    engine_stats: dict[str, Any] | None,
    messages: list[dict[str, Any]],
    extra_meta: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Attach Basalt/engine telemetry, summarize spans, and format a live console line."""
    trace.meta["prefix_hash"] = compute_prefix_hash(messages)
    trace.meta.update(extra_meta)
    if timings:
        for key in (
            "prompt_ms",
            "read_ms",
            "predicted_ms",
            "cache_n",
            "prompt_n",
            "draft_n",
            "draft_n_accepted",
            "decode_windows",
        ):
            if key in timings:
                trace.meta[key] = timings[key]
    if engine_stats:
        trace.meta.update(engine_stats)

    n_vis = int(trace.meta.get("n_vis_tokens", 0))
    prompt_n = int(trace.meta.get("prompt_n") or 0)
    if prompt_n == 0 and trace.meta.get("prompt_tokens") is not None:
        cached = int(trace.meta.get("cached_tokens") or 0)
        prompt_n = max(0, int(trace.meta["prompt_tokens"]) - cached)
        trace.meta["cache_n"] = cached
        trace.meta["prompt_n"] = prompt_n
    trace.meta["n_txt_tokens"] = max(0, prompt_n - n_vis)

    summary = summarize_turn(trace)
    trace.meta["summary"] = summary
    return trace.to_dict(), format_live_trace(trace, summary)


def finish_turn_artifacts(
    trace: TurnTrace,
    hooks: SessionHooks,
    st: StreamState,
    metrics: TurnMetrics,
    ctx: TurnArtifactContext,
) -> tuple[dict[str, Any], TurnDatasetRecord]:
    """Finalize trace + dataset record and fire optional `on_turn_trace` hook."""
    eng = hooks.engine_log.poll_turn_stats() if hooks.engine_log else None
    n_vis = ctx.n_vis_tokens if ctx.image_path else 0
    extra = {
        **ctx.gc_stats,
        "n_vis_tokens": n_vis,
        "prompt_tokens": st.prompt_tokens,
        "cached_tokens": st.cached_tokens,
        "completion_tokens": st.completion_tokens,
        "reasoning_tokens": st.reasoning_tokens,
        "thinking_wrapped": BASALT_WRAP_UP in st.reasoning,
        "frame_changed": metrics.frame_changed,
    }
    trace_dict, live_line = finalize_turn_trace(
        trace,
        timings=st.timings,
        engine_stats=eng,
        messages=ctx.messages,
        extra_meta=extra,
    )
    if hooks.on_turn_trace is not None:
        hooks.on_turn_trace(trace_dict, live_line)
    ttfa = (trace_dict["meta"].get("summary") or {}).get("ttfa_ms")
    rec = TurnDatasetRecord(
        metrics.turn_id,
        ctx.task,
        metrics.frame_changed,
        ctx.image_path,
        ctx.stamp,
        st.reasoning,
        metrics.action_text,
        tuple(st.executed_steps or ()),
        metrics.error,
        metrics.finish_reason,
        ttfa,
        ctx.user_text,
    )
    return trace_dict, rec
