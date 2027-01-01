"""Unit tests for bilingual semantic dataset generation and personal run extraction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.semantic_dataset import _assert_no_oov_leak, extract_personal_runs, generate_dataset


def _write_curated_fixture(cur: Path) -> None:
    cur.mkdir()
    s_pos = [
        {
            "open_words": ["Открой", f"чат{i}", "прочитай"],
            "tail_words": [],
            "split_word_idx": 1,
            "lang": "ru",
            "is_hard_neg": False,
        }
        for i in range(5)
    ]
    s_neg = [
        {
            "open_words": ["Но", "я", "понял", f"слово{i}"],
            "tail_words": [],
            "split_word_idx": None,
            "lang": "ru",
            "is_hard_neg": True,
        }
        for i in range(5)
    ]
    r_rows = [
        {
            "status": "ANSWER",
            "goal_text": f"Хай {i} -> Привет!",
            "chunk_text": f"Открой меню {i}",
            "label": "NEW_GOAL",
            "lang": "ru",
        }
        for i in range(5)
    ]
    (cur / "real_v2_split.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in [*s_pos, *s_neg]), encoding="utf-8"
    )
    (cur / "real_v2_route.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in r_rows), encoding="utf-8"
    )


class SemanticDatasetTests(unittest.TestCase):
    def test_generate_dataset_with_curated_dir_splits_and_isolates_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cur = Path(tmp) / "curated"
            _write_curated_fixture(cur)
            out = Path(tmp) / "v2"
            counts = generate_dataset(
                out, seed=11, n_split=100, n_route=100, curated_dir=cur, curated_repeat=2
            )
            self.assertGreater(counts["real_eval"], 0)
            ev = [json.loads(s) for s in (out / "real_eval.jsonl").read_text().splitlines()]
            ev_s = {tuple(r["open_words"]) for r in ev if r["task"] == "split"}
            ev_r = {(r["goal_text"], r["chunk_text"]) for r in ev if r["task"] == "route"}
            tr_s = [json.loads(s) for s in (out / "split_train.jsonl").read_text().splitlines()]
            tr_r = [json.loads(s) for s in (out / "route_train.jsonl").read_text().splitlines()]
            self.assertTrue(all(tuple(r["open_words"]) not in ev_s for r in tr_s))
            self.assertTrue(all((r["goal_text"], r["chunk_text"]) not in ev_r for r in tr_r))
            self.assertTrue(any(r["label"] == "NEW_GOAL" and r["status"] == "ANSWER" for r in tr_r))
            with self.assertRaises(ValueError):
                _assert_no_oov_leak([{"chunk_text": "Открой Perplexity"}])

    def test_generate_dataset_produces_balanced_splits_and_hard_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            counts = generate_dataset(out, seed=7, n_split=200, n_route=100)
            self.assertEqual(counts["split_train"], 180)
            self.assertEqual(counts["split_val"], 20)
            self.assertEqual(counts["route_train"], 90)
            self.assertEqual(counts["route_val"], 10)
            hard = [
                json.loads(line)
                for line in (out / "hard_negatives.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(len(hard) >= 10)
            self.assertTrue(all(r["split_word_idx"] is None for r in hard))
            langs = {
                json.loads(line)["lang"]
                for line in (out / "split_train.jsonl").read_text(encoding="utf-8").splitlines()
            }
            self.assertEqual(langs, {"ru", "en"})
            self.assertTrue((out / "oov_eval.jsonl").is_file())

    def test_extract_personal_runs_reads_legacy_and_unified_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            unified = runs / "20270101-130000-voice" / "goals" / "001-yt"
            unified.mkdir(parents=True)
            (unified / "goal.json").write_text(
                json.dumps({"utterances": ["Зайди на YouTube", "Открой подписки"]}),
                encoding="utf-8",
            )
            legacy = runs / "20270101-120000-old"
            legacy.mkdir(parents=True)
            (legacy / "run.json").write_text(json.dumps({"task": "Открой чат"}), encoding="utf-8")

            out = Path(tmp) / "personal.jsonl"
            n = extract_personal_runs(runs, out)
            self.assertEqual(n, 3)


if __name__ == "__main__":
    unittest.main()
