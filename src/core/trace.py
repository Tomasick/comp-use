"""End-to-end monotonic tracing and per-turn latency summarization (Layer 0)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


def mono_ns() -> int:
    """Return kernel monotonic clock in nanoseconds (shared across Python and Rust)."""
    return time.monotonic_ns()


@dataclass
class TurnTrace:
    """Collects nanosecond spans, marks, and metadata for one agent turn."""

    turn_id: str
    proc: str = "client"
    t0_ns: int = field(default_factory=mono_ns)
    spans: list[dict[str, Any]] = field(default_factory=list)
    marks: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def mark(self, name: str) -> int:
        ts = mono_ns()
        self.marks[name] = ts
        return ts

    def add_span(
        self,
        name: str,
        start_ns: int,
        dur_ns: int,
        *,
        proc: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "name": name,
            "proc": proc or self.proc,
            "start_ns": start_ns,
            "dur_ns": max(0, dur_ns),
        }
        if meta:
            entry["meta"] = meta
        self.spans.append(entry)

    @contextmanager
    def span(self, name: str, **meta: Any) -> Iterator[None]:
        start_ns = mono_ns()
        try:
            yield
        finally:
            self.add_span(name, start_ns, mono_ns() - start_ns, meta=meta or None)

    def merge(self, remote: dict[str, Any]) -> None:
        self.spans.extend(remote.get("spans", []))
        self.marks.update(remote.get("marks", {}))
        self.meta.update(remote.get("meta", {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "t0_ns": self.t0_ns,
            "spans": self.spans,
            "marks": self.marks,
            "meta": self.meta,
        }


def _span_ms(tr: TurnTrace, name: str) -> float:
    return round(sum(float(s["dur_ns"]) for s in tr.spans if s.get("name") == name) / 1e6, 2)


def _delta_ms(marks: dict[str, int], start: str, end: str) -> float | None:
    if start in marks and end in marks:
        return round((marks[end] - marks[start]) / 1e6, 2)
    return None


def summarize_turn(tr: TurnTrace) -> dict[str, Any]:
    """Compute a non-overlapping breakdown of turn latency and unaccounted gap."""
    m, meta = tr.marks, tr.meta
    ttfa_ms = (
        _delta_ms(m, "turn_start", "exec_done" if "exec_done" in m else "cli_stream_done") or 0.0
    )
    cap_ms, pack_ms = _span_ms(tr, "cap_total"), _span_ms(tr, "req_json_pack")
    preenc_ms = _span_ms(tr, "preencode_wait")
    srv_vis_prep_ms = _span_ms(tr, "srv_vis_prep") or _span_ms(tr, "cli_http_write")
    exec_map_ms, exec_input_ms = _span_ms(tr, "exec_coord_map"), _span_ms(tr, "exec_os_input")
    ttft_post200 = _delta_ms(m, "cli_sent", "cli_tok0") or 0.0
    prefill_ms = float(meta.get("prompt_ms") or 0.0)
    post_200_ms = round(max(0.0, ttft_post200 - prefill_ms), 2) if ttft_post200 > 0 else 0.0
    pre_vis_srv_ms = round(srv_vis_prep_ms + post_200_ms, 2)
    think_ms = max(0.0, _delta_ms(m, "cli_tok0", "cli_content0") or 0.0)
    ril_start = "cli_content0" if "cli_content0" in m else "cli_tok0"
    ril_end = "action_parsed" if "action_parsed" in m else "cli_stream_done"
    ril_ms = max(0.0, _delta_ms(m, ril_start, ril_end) or 0.0)
    accounted = cap_ms + preenc_ms + pack_ms + pre_vis_srv_ms + prefill_ms
    accounted += think_ms + ril_ms + exec_map_ms + exec_input_ms
    meta_ms = _span_ms(tr, "cap_meta") or _span_ms(tr, "cap_hypr_meta")
    return {
        "ttfa_ms": round(ttfa_ms, 2),
        "cap_ms": cap_ms,
        "preenc_ms": preenc_ms,
        "grab_ms": _span_ms(tr, "cap_grab"),
        "bmp_ms": _span_ms(tr, "img_transform_encode"),
        "meta_ms": meta_ms,
        "hypr_ms": meta_ms,
        "pack_ms": pack_ms,
        "srv_vis_prep_ms": srv_vis_prep_ms,
        "post_200_ms": post_200_ms,
        "pre_vis_srv_ms": pre_vis_srv_ms,
        "prefill_ms": round(prefill_ms, 2),
        "read_ms": round(float(meta.get("read_ms") or 0.0), 2),
        "think_ms": think_ms,
        "ril_ms": ril_ms,
        "exec_map_ms": exec_map_ms,
        "exec_input_ms": exec_input_ms,
        "tail_waste_ms": max(0.0, _delta_ms(m, "exec_done", "cli_stream_done") or 0.0),
        "gc_ms": _span_ms(tr, "python_gc"),
        "unaccounted_ms": round(ttfa_ms - accounted, 2),
    }


def _fmt_prefill_part(meta: dict[str, Any], s: dict[str, Any]) -> str:
    hit, p_n = meta.get("cache_n", 0), meta.get("prompt_n", 0)
    tot = int(hit) + int(p_n)
    vis, txt = meta.get("n_vis_tokens", 0), meta.get("n_txt_tokens", 0)
    return f"prefill={s['prefill_ms']:.1f}(hit={hit}/{tot},vis={vis},txt={txt})"


def _fmt_tail_part(meta: dict[str, Any], s: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    if meta.get("expert_hit_pct") is not None:
        parts.append(f"exp={meta['expert_hit_pct']:.1f}%")
    if meta.get("grammar_ms") is not None:
        parts.append(f"gram={meta['grammar_ms']:.1f}ms")
    parts.append(f"gc={s['gc_ms']:.1f}ms")
    if meta.get("ichunk_max_ms") is not None:
        parts.append(f"ichk={meta['ichunk_max_ms']:.1f}ms")
    return parts


def format_live_trace(tr: TurnTrace, summary: dict[str, Any]) -> str:
    """Format one compact single-line terminal breakdown for a completed turn."""
    meta = tr.meta
    cap_part = (
        f"cap={summary['cap_ms']:.1f}"
        f"(grab={summary['grab_ms']:.1f},bmp={summary['bmp_ms']:.1f},meta={summary['meta_ms']:.1f})"
    )
    pre_part = f" pre={summary['preenc_ms']:.1f}" if summary.get("preenc_ms", 0.0) > 0 else ""
    gen_parts: list[str] = []
    if summary["think_ms"] > 0:
        rtok = meta.get("reasoning_tokens")
        wrapped = ",CAP!" if meta.get("thinking_wrapped") else ""
        rtag = (
            f"({rtok}t{wrapped})" if rtok is not None else (f"({wrapped[1:]})" if wrapped else "")
        )
        gen_parts.append(f"think={summary['think_ms']:.1f}{rtag}")
    draft_tag = ""
    if meta.get("draft_n") is not None and meta.get("draft_n_accepted") is not None:
        draft_tag = f",draft={meta['draft_n_accepted']}/{meta['draft_n']}"
    gen_parts.append(f"ril={summary['ril_ms']:.1f}({meta.get('completion_tokens', 0)}t{draft_tag})")
    exec_tot = summary["exec_map_ms"] + summary["exec_input_ms"]
    tail = " ".join(_fmt_tail_part(meta, summary))
    return (
        f"[{tr.turn_id}] TTFA={summary['ttfa_ms']:.1f}ms | {cap_part}{pre_part} "
        f"pack={summary['pack_ms']:.1f} | vis+srv={summary['pre_vis_srv_ms']:.1f} "
        f"{_fmt_prefill_part(meta, summary)} {' '.join(gen_parts)} | "
        f"exec={exec_tot:.1f} | {tail} | gap={summary['unaccounted_ms']:.1f}ms"
    )
