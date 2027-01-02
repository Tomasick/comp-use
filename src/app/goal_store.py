"""Unified `runs/<session>/goals/<goal>/` store for persistent voice/chat/run launches."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.dataset import DatasetRecorder, TaskCaptureHandle
from app.runlog import slugify
from core.semantic_types import RouteDecision
from core.types import HarnessConfig
from engine.ports import SessionResult


@dataclass(slots=True)
class GoalHandle:
    """Mutable accumulator representing one logical goal directory inside a launch session."""

    goal_id: int
    slug: str
    out_dir: Path
    utterances: list[str] = field(default_factory=list)
    turns: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    ttft_sum_ms: float = 0.0
    ttft_count: int = 0
    collapsed_images: int = 0
    status: str = "active"
    last_text: str = ""
    started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_summary(self, config: HarnessConfig | None = None) -> dict[str, Any]:
        """Return JSON-serializable cumulative metrics for `goal.json`."""
        cfg = config or HarnessConfig()
        hit_pct = (
            round(self.cached_tokens / self.prompt_tokens * 100.0, 1)
            if self.prompt_tokens > 0
            else 0.0
        )
        avg_ttft = round(self.ttft_sum_ms / self.ttft_count, 1) if self.ttft_count else None
        return {
            "goal_id": self.goal_id,
            "slug": self.slug,
            "task": self.utterances[0] if self.utterances else "",
            "utterances": list(self.utterances),
            "status": self.status,
            "text": self.last_text,
            "turns": self.turns,
            "total_prompt_tokens": self.prompt_tokens,
            "total_cached_tokens": self.cached_tokens,
            "cache_hit_pct": hit_pct,
            "avg_ttft_ms": avg_ttft,
            "collapsed_images": self.collapsed_images,
            "effort": cfg.effort,
            "reasoning_budget_tokens": cfg.reasoning_budget_tokens,
            "temperature": cfg.temperature,
            "thinking_temperature": cfg.thinking_temperature,
            "thinking_mode": cfg.thinking_mode,
            "dynamic_thinking": cfg.dynamic_thinking,
            "max_chain_steps": cfg.effective_max_chain_steps,
            "canvas": f"{cfg.canvas_w}x{cfg.canvas_h}",
            "started_at": self.started_at,
        }


def _allocate_session_dir(runs_dir: Path, mode: str) -> Path:
    base = f"{time.strftime('%Y%m%d-%H%M%S')}-{slugify(mode)}"
    for idx in range(1, 1000):
        candidate = runs_dir / (base if idx == 1 else f"{base}-{idx}")
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate unique session dir for {base}")


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


class SessionRunStore:
    """Creates one directory per agent launch with append-only `goals/<NNN>-<slug>/` subdirs."""

    def __init__(
        self,
        runs_dir: Path,
        *,
        mode: str,
        monitor_name: str,
        session_id: str,
    ) -> None:
        self._lock = threading.Lock()
        self.mode = mode
        self.monitor_name = monitor_name
        self.session_id = session_id
        self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.session_dir = _allocate_session_dir(runs_dir, mode)
        self.goals_dir = self.session_dir / "goals"
        self.goals_dir.mkdir(parents=True, exist_ok=True)
        self.stt_log_path = self.session_dir / "stt.jsonl"
        self._next_goal_id = 1
        self._goals: list[GoalHandle] = []
        self._active_goal: GoalHandle | None = None
        self._write_session_index_locked()

    def _write_session_index_locked(self) -> None:
        payload = {
            "session_id": self.session_id,
            "mode": self.mode,
            "monitor": self.monitor_name,
            "started_at": self.started_at,
            "goals": [
                {
                    "goal_id": g.goal_id,
                    "dir": f"goals/{g.out_dir.name}",
                    "status": g.status,
                    "turns": g.turns,
                    "utterances": list(g.utterances),
                }
                for g in self._goals
            ],
        }
        (self.session_dir / "session.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def select_goal(self, utterance: str, decision: RouteDecision) -> GoalHandle:
        """Reuse the active goal on `CONTINUE_GOAL`/`CORRECT_GOAL`, else open a new subdir."""
        with self._lock:
            if decision in ("CONTINUE_GOAL", "CORRECT_GOAL") and self._active_goal is not None:
                self._active_goal.utterances.append(utterance)
                self._active_goal.status = "active"
                self._write_session_index_locked()
                return self._active_goal
            goal_id = self._next_goal_id
            self._next_goal_id += 1
            slug = slugify(utterance)
            out_dir = self.goals_dir / f"{goal_id:03d}-{slug}"
            (out_dir / "frames").mkdir(parents=True, exist_ok=True)
            handle = GoalHandle(
                goal_id=goal_id,
                slug=slug,
                out_dir=out_dir,
                utterances=[utterance],
            )
            self._goals.append(handle)
            self._active_goal = handle
            self._write_session_index_locked()
            return handle

    def reset_active_goal(self) -> None:
        """Clear the active goal pointer so the next utterance opens a fresh goal directory."""
        with self._lock:
            self._active_goal = None

    def append_result(
        self,
        handle: GoalHandle,
        result: SessionResult,
        *,
        config: HarnessConfig,
        recorder: DatasetRecorder | None = None,
        capture_handle: TaskCaptureHandle | None = None,
        dataset_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Append turns, traces, and dataset rows into `handle.out_dir` and update summaries."""
        handle.out_dir.mkdir(parents=True, exist_ok=True)
        _append_jsonl(handle.out_dir / "turns.jsonl", [asdict(t) for t in result.turns])
        if result.traces:
            _append_jsonl(handle.out_dir / "trace.jsonl", list(result.traces))
        if recorder is not None and result.records:
            recorder.write_dataset(
                handle.out_dir,
                result.records,
                meta=dataset_meta or {},
                handle=capture_handle,
                append=True,
            )
        with self._lock:
            handle.turns += len(result.turns)
            handle.prompt_tokens += sum(t.prompt_tokens or 0 for t in result.turns)
            handle.cached_tokens += sum(t.cached_tokens or 0 for t in result.turns)
            ttfts = [t.ttft_ms for t in result.turns if t.ttft_ms is not None]
            handle.ttft_sum_ms += sum(ttfts)
            handle.ttft_count += len(ttfts)
            handle.collapsed_images += sum(t.collapsed_images for t in result.turns)
            handle.status = result.status
            handle.last_text = result.text
            summary = handle.to_summary(config)
            (handle.out_dir / "goal.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._write_session_index_locked()
        return handle.out_dir
