"""Scoring, summary table formatting, and JSON report writer for live eval runs."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from engine.ports import SessionResult
from scripts.eval_sandbox.pages import EvalTaskSpec
from scripts.eval_sandbox.server import TaskTelemetry

_TRUNCATION_MARKER = "I have thought about this long enough"


@dataclass(frozen=True, slots=True)
class TaskEvalResult:
    """Scored outcome for one live sandbox task run."""

    task: str
    passed: bool
    agent_status: str
    turns: int
    elapsed_s: float
    clicks_total: int
    clicks_hit: int
    hit_rate_pct: float | None
    median_abs_dx_px: float | None
    median_abs_dy_px: float | None
    blind_turns: int
    think_truncations: int
    focus_lost_clicks: int
    blur_events: int
    steps_done: tuple[str, ...]
    missing_steps: tuple[str, ...]


def _opt_median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def evaluate_task_outcome(
    spec: EvalTaskSpec,
    result: SessionResult,
    telemetry: TaskTelemetry,
    elapsed_s: float,
) -> TaskEvalResult:
    """Combine agent `SessionResult` and browser `TaskTelemetry` into a scored result."""
    missing = tuple(s for s in spec.required_steps if s not in telemetry.steps)
    passed = telemetry.completed and not missing
    clicks_total = len(telemetry.clicks)
    clicks_hit = sum(1 for c in telemetry.clicks if c.get("hit"))
    hit_rate = round(clicks_hit / clicks_total * 100.0, 1) if clicks_total else None
    dxs = [
        abs(float(c["dx_px"])) for c in telemetry.clicks if isinstance(c.get("dx_px"), (int, float))
    ]
    dys = [
        abs(float(c["dy_px"])) for c in telemetry.clicks if isinstance(c.get("dy_px"), (int, float))
    ]
    focus_lost = sum(1 for c in telemetry.clicks if c.get("has_focus") is False)
    blind_turns = sum(
        1 for t in result.turns if not t.frame_changed and (t.prompt_tokens or 0) < 4000
    )
    truncations = sum(1 for r in result.records if _TRUNCATION_MARKER in r.reasoning)
    return TaskEvalResult(
        task=spec.name,
        passed=passed,
        agent_status=result.status,
        turns=len(result.turns),
        elapsed_s=round(elapsed_s, 2),
        clicks_total=clicks_total,
        clicks_hit=clicks_hit,
        hit_rate_pct=hit_rate,
        median_abs_dx_px=_opt_median(dxs),
        median_abs_dy_px=_opt_median(dys),
        blind_turns=blind_turns,
        think_truncations=truncations,
        focus_lost_clicks=focus_lost,
        blur_events=telemetry.focus_lost_events,
        steps_done=tuple(telemetry.steps),
        missing_steps=missing,
    )


def format_eval_table(results: Sequence[TaskEvalResult]) -> str:
    """Format an aligned plain-text summary table for live evaluation results."""
    header = (
        f"{'task':12s} {'res':4s} {'turns':>5s} {'time':>6s} {'hits':>8s} "
        f"{'med|dx,dy|':>11s} {'blind':>5s} {'trunc':>5s} {'blur':>4s}  missing"
    )
    rows = [header, "-" * len(header)]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        hits = f"{r.clicks_hit}/{r.clicks_total}"
        if r.median_abs_dx_px is not None and r.median_abs_dy_px is not None:
            med = f"{r.median_abs_dx_px:.1f},{r.median_abs_dy_px:.1f}"
        else:
            med = "n/a"
        miss = ",".join(r.missing_steps) if r.missing_steps else "-"
        rows.append(
            f"{r.task:12s} {status:4s} {r.turns:5d} {r.elapsed_s:5.1f}s {hits:>8s} "
            f"{med:>11s} {r.blind_turns:5d} {r.think_truncations:5d} {r.blur_events:4d}  {miss}"
        )
    passed_count = sum(1 for r in results if r.passed)
    rows.append(f"\nTotal: {passed_count}/{len(results)} passed")
    return "\n".join(rows)


def write_eval_report(
    out_dir: Path,
    results: Sequence[TaskEvalResult],
    meta: dict[str, Any],
) -> Path:
    """Write a timestamped JSON report of live eval results and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}-live-eval.json"
    payload = {
        "timestamp": stamp,
        "meta": meta,
        "all_passed": all(r.passed for r in results),
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
