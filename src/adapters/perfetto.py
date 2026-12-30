"""Perfetto / Chrome Trace Event JSON exporter for `trace.jsonl` files (Layer 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _event(
    name: str, tid: str, proc: str, start_ns: int, dur_ns: int, args: dict[str, Any]
) -> dict[str, Any]:
    return {
        "name": name,
        "cat": tid,
        "ph": "X",
        "pid": proc,
        "tid": tid,
        "ts": start_ns / 1000.0,
        "dur": dur_ns / 1000.0,
        "args": args,
    }


def _synthetic_basalt_events(rec: dict[str, Any]) -> list[dict[str, Any]]:
    tid = rec["turn_id"]
    m, meta = rec.get("marks", {}), rec.get("meta", {})
    summary = meta.get("summary") or {}
    events: list[dict[str, Any]] = []
    cli_req, cli_sent, cli_tok0 = m.get("cli_req_start"), m.get("cli_sent"), m.get("cli_tok0")
    prefill_ns = int(float(summary.get("prefill_ms") or 0.0) * 1e6)
    vis_args = {"n_vis_tokens": meta.get("n_vis_tokens", 0)}
    if cli_req is not None and cli_sent is not None and cli_sent > cli_req:
        events.append(
            _event("basalt_vis_and_srv", tid, "basalt", cli_req, cli_sent - cli_req, vis_args)
        )
    elif cli_sent is not None and cli_tok0 is not None and cli_tok0 > cli_sent:
        vis_dur = max(0, (cli_tok0 - cli_sent) - prefill_ns)
        if vis_dur > 0:
            events.append(_event("basalt_vis_and_srv", tid, "basalt", cli_sent, vis_dur, vis_args))
    if cli_tok0 is not None and prefill_ns > 0:
        p_args = {"cache_n": meta.get("cache_n", 0), "prompt_n": meta.get("prompt_n", 0)}
        events.append(
            _event("basalt_prefill", tid, "basalt", cli_tok0 - prefill_ns, prefill_ns, p_args)
        )
    stream_done = m.get("cli_stream_done")
    if cli_tok0 is not None and stream_done is not None and stream_done > cli_tok0:
        d_args = {
            "completion_tokens": meta.get("completion_tokens", 0),
            "expert_hit_pct": meta.get("expert_hit_pct"),
        }
        events.append(
            _event("basalt_decode", tid, "basalt", cli_tok0, stream_done - cli_tok0, d_args)
        )
    return events


def export_perfetto(jsonl_path: Path, out_path: Path) -> int:
    """Convert a `trace.jsonl` file into Chrome/Perfetto Trace Event JSON."""
    events: list[dict[str, Any]] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        tid = rec["turn_id"]
        events.extend(
            _event(s["name"], tid, s["proc"], s["start_ns"], s["dur_ns"], s.get("meta", {}))
            for s in rec.get("spans", [])
        )
        events.extend(_synthetic_basalt_events(rec))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return len(events)
