"""Structured run telemetry logger (`runs/<timestamp>-<slug>/{run.json, turns.jsonl}`)."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.dataset import DatasetRecorder, TaskCaptureHandle
from core.types import HarnessConfig
from engine.ports import SessionResult

_SLUG_RE = re.compile(r"[^a-z0-9а-яё]+", re.IGNORECASE)


def slugify(text: str) -> str:
    """Build a short filesystem-safe slug from a Russian or English task description."""
    cleaned = _SLUG_RE.sub("-", text.lower()).strip("-")
    return cleaned[:40] or "task"


def summarize_result(
    task: str,
    result: SessionResult,
    *,
    monitor_name: str,
    session_id: str,
    config: HarnessConfig | None = None,
) -> dict[str, Any]:
    """Aggregate KV-cache hit rate, latency, and turn counts for one task run."""
    cfg = config or HarnessConfig()
    prompt_total = sum(t.prompt_tokens or 0 for t in result.turns)
    cached_total = sum(t.cached_tokens or 0 for t in result.turns)
    ttfts = [t.ttft_ms for t in result.turns if t.ttft_ms is not None]
    avg_ttft = round(sum(ttfts) / len(ttfts), 1) if ttfts else None
    hit_pct = round(cached_total / prompt_total * 100.0, 1) if prompt_total > 0 else 0.0
    return {
        "task": task,
        "status": result.status,
        "text": result.text,
        "monitor": monitor_name,
        "session_id": session_id,
        "effort": cfg.effort,
        "temperature": cfg.temperature,
        "thinking_temperature": cfg.thinking_temperature,
        "frequency_penalty": cfg.frequency_penalty,
        "presence_penalty": cfg.presence_penalty,
        "repetition_penalty": cfg.repetition_penalty,
        "penalty_last_n": cfg.penalty_last_n,
        "reasoning_budget_tokens": cfg.reasoning_budget_tokens,
        "turns": len(result.turns),
        "total_prompt_tokens": prompt_total,
        "total_cached_tokens": cached_total,
        "cache_hit_pct": hit_pct,
        "avg_ttft_ms": avg_ttft,
        "collapsed_images": sum(t.collapsed_images for t in result.turns),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def make_run_dir(runs_dir: Path, task: str) -> Path:
    """Create and return a unique timestamped directory under `runs_dir` for one task run."""
    base = f"{time.strftime('%Y%m%d-%H%M%S')}-{slugify(task)}"
    for idx in range(1, 1000):
        candidate = runs_dir / (base if idx == 1 else f"{base}-{idx}")
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate unique run dir for {base}")


def write_run_files(
    out_dir: Path,
    task: str,
    result: SessionResult,
    *,
    monitor_name: str,
    session_id: str,
    config: HarnessConfig | None = None,
) -> Path:
    """Write `run.json`, `turns.jsonl`, and optional `trace.jsonl` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_result(
        task, result, monitor_name=monitor_name, session_id=session_id, config=config
    )
    (out_dir / "run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [json.dumps(asdict(turn), ensure_ascii=False) for turn in result.turns]
    (out_dir / "turns.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), "utf-8")
    if result.traces:
        tr_lines = [json.dumps(tr, ensure_ascii=False) for tr in result.traces]
        (out_dir / "trace.jsonl").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
    return out_dir


@dataclass(frozen=True, slots=True)
class LogSaveJob:
    """Self-contained snapshot for non-blocking end-of-task log and dataset persistence."""

    out_dir: Path
    task: str
    result: SessionResult
    monitor_name: str
    session_id: str
    config: HarnessConfig
    dataset_meta: dict[str, Any]
    recorder: DatasetRecorder | None = None
    handle: TaskCaptureHandle | None = None


def _run_save_job(job: LogSaveJob) -> None:
    write_run_files(
        job.out_dir,
        job.task,
        job.result,
        monitor_name=job.monitor_name,
        session_id=job.session_id,
        config=job.config,
    )
    if job.recorder is not None and job.result.records:
        job.recorder.write_dataset(
            job.out_dir, job.result.records, meta=job.dataset_meta, handle=job.handle
        )


class AsyncLogSaver:
    """Runs `write_run_files` and PNG dataset flushing off the `asyncio` event loop."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    def schedule(self, job: LogSaveJob) -> None:
        """Queue `job` on a worker thread so the next voice/chat turn starts immediately."""
        task = asyncio.create_task(self._execute(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def schedule_fn(self, label: Path, fn: Callable[[], Path]) -> None:
        """Queue an arbitrary persistence callable on a worker thread."""
        task = asyncio.create_task(self._execute_fn(label, fn))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _execute_fn(self, label: Path, fn: Callable[[], Path]) -> None:
        try:
            out_dir = await asyncio.to_thread(fn)
            print(f"  log: {out_dir}", flush=True)
        except OSError as exc:
            print(f"  [log error] {label}: {exc}", file=sys.stderr, flush=True)

    async def _execute(self, job: LogSaveJob) -> None:
        try:
            await asyncio.to_thread(_run_save_job, job)
            print(f"  log: {job.out_dir}", flush=True)
        except OSError as exc:
            print(f"  [log error] {job.out_dir}: {exc}", file=sys.stderr, flush=True)

    async def flush(self) -> None:
        """Wait for all scheduled background log saves to complete."""
        while self._tasks:
            pending = list(self._tasks)
            await asyncio.gather(*pending, return_exceptions=True)
