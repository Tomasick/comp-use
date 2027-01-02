"""CPU latency benchmark, hard-negative safety check, route eval, and `stt.jsonl` replay."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adapters.semantic import OnnxSemanticPredictor, SemanticRouterConfig  # noqa: E402 - script path
from app.voice_goal import VoiceGoalTracker  # noqa: E402 - script path
from core.semantic_types import ROUTE_LABELS  # noqa: E402 - script path


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * p))], 2)


def _eval_hard_negatives(pred: OnnxSemanticPredictor, path: Path) -> tuple[int, int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    false_splits = 0
    for row in rows:
        res = pred.predict_split(row["open_words"], row["tail_words"])
        if res.split_word_idx is not None:
            false_splits += 1
            print(
                f"  [FALSE SPLIT] open={row['open_words']} idx={res.split_word_idx} "
                f"conf={res.confidence}"
            )
    return false_splits, len(rows)


def _eval_routes(pred: OnnxSemanticPredictor, path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    route_rows = [r for r in rows if r.get("task", "route") == "route"]
    if not route_rows:
        print(f"route_eval {path.name}: 0 route rows")
        return
    matrix: dict[str, Counter[str]] = {lbl: Counter() for lbl in ROUTE_LABELS}
    hit = false_corr = non_corr = false_new = non_new = 0
    for r in route_rows:
        st, goal, chunk, true_lbl = r["status"], r.get("goal_text", ""), r["chunk_text"], r["label"]
        res = pred.predict_route(st, goal, chunk)
        matrix[true_lbl][res.decision] += 1
        if res.decision == true_lbl:
            hit += 1
        else:
            print(
                f"  [MISS] true={true_lbl} pred={res.decision}({res.confidence:.2f}) "
                f"[{st}] {chunk!r}"
            )
        if true_lbl != "CORRECT_GOAL":
            non_corr += 1
            false_corr += int(res.decision == "CORRECT_GOAL")
        if true_lbl != "NEW_GOAL":
            non_new += 1
            false_new += int(res.decision == "NEW_GOAL")
    n = len(route_rows)
    print(
        f"route_eval {path.name}: acc={hit}/{n} ({hit / n * 100:.1f}%) "
        f"false_corr={false_corr}/{max(1, non_corr)} ({false_corr / max(1, non_corr) * 100:.1f}%) "
        f"false_new={false_new}/{max(1, non_new)} ({false_new / max(1, non_new) * 100:.1f}%)"
    )
    print("  confusion (rows=true, cols=pred):", ", ".join(lbl[:4] for lbl in ROUTE_LABELS))
    for lbl in ROUTE_LABELS:
        vals = " ".join(f"{matrix[lbl][c]:4d}" for c in ROUTE_LABELS)
        print(f"    {lbl:13s}: {vals}")


def _bench_latency(pred: OnnxSemanticPredictor) -> tuple[list[float], list[float]]:
    split_ms: list[float] = []
    route_ms: list[float] = []
    samples = [
        (["зайди", "на", "ютуб"], ["открой", "подписки"]),
        (["open", "chrome"], ["go", "to", "github"]),
        (["найди", "том", "и", "джерри"], []),
        (["напиши", "артёму", "что", "он", "идёт"], []),
    ]
    for open_w, tail_w in samples:
        pred.predict_split(open_w, tail_w)
        pred.predict_route("DONE", " ".join(open_w), "открой подписки")
    for idx in range(50):
        open_w, tail_w = samples[idx % len(samples)]
        split_ms.append(pred.predict_split(open_w, tail_w).latency_ms)
        route_ms.append(pred.predict_route("DONE", " ".join(open_w), "открой подписки").latency_ms)
    return split_ms, route_ms


def _replay_stt_log(pred: OnnxSemanticPredictor, path: Path) -> None:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    finals = [
        str(r.get("e2e") or r.get("raw") or "").strip()
        for r in lines
        if r.get("type") == "voice_end" and str(r.get("e2e") or r.get("raw") or "").strip()
    ]
    tracker = VoiceGoalTracker(None, idle_reset_s=300.0)
    counts: Counter[str] = Counter()
    early_splits = 0
    for text in finals:
        words = text.split()
        if (
            len(words) >= 4
            and pred.predict_split(words[:-1], words[-1:]).split_word_idx is not None
        ):
            early_splits += 1
        res = pred.predict_route(tracker.status, tracker.goal_text, text)
        counts[res.decision] += 1
        if res.decision in ("CORRECT_GOAL", "NEW_GOAL"):
            print(f"  [{res.decision:12s} {res.confidence:.2f}] [{tracker.status:6s}] {text!r}")
        if res.decision == "NOISE":
            continue
        tracker.on_goal_dispatched(text, res.decision)
        tracker.on_goal_finished("done")
    print(
        f"replay {path.parent.name}/{path.name}: utterances={len(finals)} "
        f"NEW={counts['NEW_GOAL']} CONT={counts['CONTINUE_GOAL']} "
        f"CORR={counts['CORRECT_GOAL']} NOISE={counts['NOISE']} early_splits={early_splits}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate semantic STT ONNX router on CPU")
    parser.add_argument("--model-dir", type=Path, default=Path("stt/models/semantic-router"))
    parser.add_argument("--hard-negatives", type=Path, default=None)
    parser.add_argument("--route-eval", type=Path, default=None)
    parser.add_argument("--replay", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args: Any = parser.parse_args(argv)

    cfg = SemanticRouterConfig(enabled=True, model_dir=args.model_dir, threads=args.threads)
    pred = OnnxSemanticPredictor(cfg)
    try:
        split_ms, route_ms = _bench_latency(pred)
        print(
            f"latency_split_ms: p50={_percentile(split_ms, 0.5)} "
            f"p95={_percentile(split_ms, 0.95)} p99={_percentile(split_ms, 0.99)}"
        )
        print(
            f"latency_route_ms: p50={_percentile(route_ms, 0.5)} "
            f"p95={_percentile(route_ms, 0.95)} p99={_percentile(route_ms, 0.99)}"
        )
        if args.hard_negatives is not None and args.hard_negatives.is_file():
            bad, total = _eval_hard_negatives(pred, args.hard_negatives)
            print(f"hard_neg_false_splits: {bad}/{total} ({bad / max(1, total) * 100:.2f}%)")
        if args.route_eval is not None and args.route_eval.is_file():
            _eval_routes(pred, args.route_eval)
        if args.replay is not None and args.replay.is_file():
            _replay_stt_log(pred, args.replay)
    finally:
        pred.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
