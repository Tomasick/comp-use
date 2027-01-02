"""Unit tests for unified `runs/<session>/goals/<goal>/` storage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.dataset import DatasetRecorder
from app.goal_store import SessionRunStore
from core.types import HarnessConfig
from engine.ports import SessionResult, TurnDatasetRecord, TurnMetrics


def _sample_turn(turn_id: int, prompt: int, cached: int, ttft: float) -> TurnMetrics:
    return TurnMetrics(
        turn_id=turn_id,
        frame_changed=True,
        ttft_ms=ttft,
        total_ms=ttft + 100.0,
        prompt_tokens=prompt,
        completion_tokens=20,
        cached_tokens=cached,
        finish_reason="stop",
        action_text="«click!500,500»",
        error=None,
        collapsed_images=0,
    )


def _sample_record(turn_id: int, task: str) -> TurnDatasetRecord:
    return TurnDatasetRecord(
        turn_id=turn_id,
        task=task,
        frame_changed=True,
        image_path=None,
        stamp="t=0",
        reasoning="ok",
        action_text="«click!500,500»",
        executed_steps=(),
        error=None,
        finish_reason="stop",
        ttfa_ms=100.0,
        user_text=task,
    )


def _make_result(turn_id: int, task: str, prompt: int, cached: int, ttft: float) -> SessionResult:
    return SessionResult(
        status="done",
        text="ok",
        turns=(_sample_turn(turn_id, prompt, cached, ttft),),
        records=(_sample_record(turn_id, task),),
        traces=({"turn_id": f"T{turn_id:03d}"},),
    )


class SessionRunStoreTests(unittest.TestCase):
    def test_append_only_goal_continuation_and_new_goal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            store = SessionRunStore(runs_dir, mode="voice", monitor_name="DP-1", session_id="sid-1")
            cfg = HarnessConfig()
            self.assertEqual(len(list(runs_dir.iterdir())), 1)
            self.assertEqual(store.stt_log_path, store.session_dir / "stt.jsonl")
            g1 = store.select_goal("Зайди на YouTube", "NEW_GOAL")
            recorder = DatasetRecorder()
            try:
                cap1 = recorder.begin_task(g1.out_dir)
                r1 = _make_result(1, "Зайди на YouTube", 1000, 800, 200.0)
                store.append_result(g1, r1, config=cfg, recorder=recorder, capture_handle=cap1)
                g1_cont = store.select_goal("Открой подписки", "CONTINUE_GOAL")
                self.assertIs(g1_cont, g1)
                cap2 = recorder.begin_task(g1.out_dir)
                r2 = _make_result(2, "Открой подписки", 2000, 1800, 400.0)
                store.append_result(g1_cont, r2, config=cfg, recorder=recorder, capture_handle=cap2)
            finally:
                recorder.close()
            self._assert_continued_goal(runs_dir, store, g1.out_dir)

    def _assert_continued_goal(self, runs_dir: Path, store: SessionRunStore, out: Path) -> None:
        turns = [json.loads(line) for line in (out / "turns.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual([t["turn_id"] for t in turns], [1, 2])
        self.assertEqual(len((out / "dataset.jsonl").read_text("utf-8").splitlines()), 2)
        self.assertEqual(len((out / "trace.jsonl").read_text("utf-8").splitlines()), 2)
        goal_json = json.loads((out / "goal.json").read_text("utf-8"))
        self.assertEqual(goal_json["turns"], 2)
        self.assertEqual(goal_json["total_prompt_tokens"], 3000)
        self.assertEqual(goal_json["total_cached_tokens"], 2600)
        self.assertAlmostEqual(goal_json["avg_ttft_ms"], 300.0)
        for key in (
            "reasoning_budget_tokens",
            "thinking_temperature",
            "thinking_mode",
            "max_chain_steps",
            "dynamic_thinking",
            "canvas",
        ):
            self.assertIn(key, goal_json)
        g2 = store.select_goal("Напиши Артёму", "NEW_GOAL")
        self.assertTrue(g2.out_dir.name.startswith("002-"))
        self.assertEqual(len(list(runs_dir.iterdir())), 1)
        session_json = json.loads((store.session_dir / "session.json").read_text("utf-8"))
        self.assertEqual(len(session_json["goals"]), 2)


if __name__ == "__main__":
    unittest.main()
