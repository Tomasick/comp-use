"""CPU latency benchmark, hard-negative safety check, and `stt.jsonl` replay evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adapters.semantic import OnnxSemanticPredictor, SemanticRouterConfig  # noqa: E402 - script path
from core.semantic_types import GoalStatus  # noqa: E402 - script path


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * p))
    return round(ordered[idx], 2)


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


def _bench_latency(pred: OnnxSemanticPredictor) -> tuple[list[float], list[float]]:
    split_ms: list[float] = []
    route_ms: list[float] = []
    samples = [
        (["зайди", "на", "ютуб"], ["открой", "подписки"]),
        (["open", "chrome"], ["go", "to", "github"]),
        (["найди", "том", "и", "джерри"], []),
        (["напиши", "артёму", "что", "он", "идёт"], []),
    ]
    # Warm up ONNX kernels before measuring.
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
    goals = 0
    noise = 0
    continued = 0
    status: GoalStatus = "NONE"
    cur_goal = ""
    early_splits = 0
    for text in finals:
        words = text.split()
        if len(words) >= 4:
            split_res = pred.predict_split(words[:-1], words[-1:])
            if split_res.split_word_idx is not None:
                early_splits += 1
        route_res = pred.predict_route(status, cur_goal, text)
        if route_res.decision == "NOISE":
            noise += 1
            continue
        if route_res.decision == "NEW_GOAL" or status == "NONE":
            goals += 1
            cur_goal = text
        else:
            continued += 1
            cur_goal = f"{cur_goal} | {text}"[-200:]
        status = "DONE"
    print(
        f"replay {path.name}: utterances={len(finals)} goals={goals} "
        f"continued={continued} noise_dropped={noise} early_splits={early_splits}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate semantic STT ONNX router on CPU")
    parser.add_argument("--model-dir", type=Path, default=Path("stt/models/semantic-router"))
    parser.add_argument("--hard-negatives", type=Path, default=None)
    parser.add_argument("--replay", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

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
            rate = bad / total if total else 0.0
            print(f"hard_neg_false_splits: {bad}/{total} ({rate * 100:.2f}%)")
        if args.replay is not None and args.replay.is_file():
            _replay_stt_log(pred, args.replay)
    finally:
        pred.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
