"""Unit tests for CPU ONNX semantic predictor decoding, worker coalescing, and STTRouter."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from pathlib import Path

from adapters.semantic import (
    AsyncSemanticWorker,
    SemanticRouterConfig,
    try_load_semantic_worker,
)
from adapters.semantic.onnx_predictor import decode_route_logits, decode_split_logits
from adapters.stt_router import STTRouter
from core.semantic_types import GoalStatus, RouteGateConfig, RouteResult, SplitResult


class _FakePredictor:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.split_idx: int | None = None
        self.closed = False

    def predict_split(self, open_words: Sequence[str], tail_words: Sequence[str]) -> SplitResult:
        self.calls.append((tuple(open_words), tuple(tail_words)))
        self.started.set()
        self.gate.wait(timeout=2.0)
        return SplitResult(self.split_idx, 0.92 if self.split_idx is not None else 0.1, 1.5)

    def predict_route(self, status: GoalStatus, goal_text: str, chunk_text: str) -> RouteResult:
        return RouteResult("CONTINUE_GOAL" if status == "ACTIVE" else "NEW_GOAL", 0.9, 1.0)

    def close(self) -> None:
        self.closed = True


class SemanticDecoderTests(unittest.TestCase):
    def test_decode_split_logits_masks_tail_and_special_tokens(self) -> None:
        # open=["Зайди", "на", "YouTube"] (len 3), [TAIL]=3, tail=["открой"]=4
        word_ids: list[int | None] = [None, 0, 1, 2, 2, 3, 4, None]
        logits = [
            [0.0, 9.0],  # CLS -> ignored
            [5.0, 0.0],  # word 0
            [5.0, 0.0],  # word 1
            [0.0, 9.0],  # word 2 subword 0 (not final) -> ignored
            [5.0, 0.0],  # word 2 subword 1 (final) -> no split
            [0.0, 9.0],  # [TAIL] -> ignored
            [0.0, 9.0],  # tail word -> ignored
            [0.0, 9.0],  # SEP -> ignored
        ]
        idx, _conf = decode_split_logits(logits, word_ids, 3, min_open_words=2, threshold=0.65)
        self.assertIsNone(idx)

    def test_decode_split_logits_uses_final_subword_and_min_open_words(self) -> None:
        word_ids: list[int | None] = [None, 0, 1, 2, 2, None]
        logits = [
            [5.0, 0.0],
            [0.0, 5.0],  # word 0 high, but min_open_words=2 ignores it
            [5.0, 0.0],  # word 1 low
            [5.0, 0.0],  # word 2 subword 0 low
            [0.0, 4.0],  # word 2 subword 1 high -> split after word 2
            [5.0, 0.0],
        ]
        idx, conf = decode_split_logits(logits, word_ids, 3, min_open_words=2, threshold=0.65)
        self.assertEqual(idx, 2)
        self.assertGreater(conf, 0.9)

        # When tail is empty, allowed_open_len = len(open) - 1 masks the final volatile word.
        idx_margin, _ = decode_split_logits(logits, word_ids, 2, min_open_words=2, threshold=0.65)
        self.assertIsNone(idx_margin)

    def test_decode_route_logits_downgrades_low_confidence_noise(self) -> None:
        # CONTINUE=0.25, CORRECT=0.20, NEW=0.20, NOISE=0.35 -> below min_noise_conf=0.55
        decision, _conf = decode_route_logits([0.2, 0.0, 0.0, 0.5], min_noise_conf=0.55)
        self.assertEqual(decision, "CONTINUE_GOAL")

        decision_hi, _conf_hi = decode_route_logits([0.0, 0.0, 0.0, 4.0], min_noise_conf=0.55)
        self.assertEqual(decision_hi, "NOISE")

    def test_decode_route_logits_status_mask_and_destructive_gates(self) -> None:
        gates = RouteGateConfig(
            noise_min_conf=0.60, correct_min_conf=0.72, new_goal_min_conf=0.68, temperature=1.0
        )
        # status=NONE masks out CONTINUE/CORRECT even if their logits dominate.
        dec_none, _ = decode_route_logits([5.0, 4.0, 1.0, 0.0], status="NONE", gates=gates)
        self.assertEqual(dec_none, "NEW_GOAL")

        # Weak CORRECT_GOAL (~0.55) with active goal falls back to CONTINUE_GOAL.
        dec_corr_weak, _ = decode_route_logits([0.5, 1.0, 0.0, -1.0], status="ACTIVE", gates=gates)
        self.assertEqual(dec_corr_weak, "CONTINUE_GOAL")

        # Strong CORRECT_GOAL (>0.90) is preserved.
        dec_corr_hi, _ = decode_route_logits([0.0, 4.0, 0.0, -1.0], status="ACTIVE", gates=gates)
        self.assertEqual(dec_corr_hi, "CORRECT_GOAL")

        # Weak NEW_GOAL (~0.55) with active goal falls back to CONTINUE_GOAL.
        dec_new_weak, _ = decode_route_logits([0.5, 0.0, 1.0, -1.0], status="DONE", gates=gates)
        self.assertEqual(dec_new_weak, "CONTINUE_GOAL")


class AsyncSemanticWorkerAndRouterTests(unittest.TestCase):
    def test_missing_model_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SemanticRouterConfig(enabled=True, model_dir=Path(tmp) / "missing")
            worker, reason = try_load_semantic_worker(cfg)
            self.assertIsNone(worker)
            self.assertIsNotNone(reason)
            assert reason is not None
            self.assertIn("committed", reason)

        worker_off, reason_off = try_load_semantic_worker(SemanticRouterConfig(enabled=False))
        self.assertIsNone(worker_off)
        self.assertIn("disabled", reason_off or "")

    def test_worker_coalesces_stale_split_jobs(self) -> None:
        pred = _FakePredictor()
        pred.gate.clear()
        worker = AsyncSemanticWorker(pred)
        seen: list[int] = []
        done = threading.Event()
        try:
            worker.submit_split(1, 1, ["Зайди", "на"], [], lambda _u, r, _s: seen.append(r))
            self.assertTrue(pred.started.wait(timeout=1.0))
            worker.submit_split(
                1, 2, ["Зайди", "на", "YouTube"], [], lambda _u, r, _s: seen.append(r)
            )
            worker.submit_split(
                1,
                3,
                ["Зайди", "на", "YouTube", "открой"],
                [],
                lambda _u, r, _s: (seen.append(r), done.set())[1] and None,
            )
            pred.gate.set()
            self.assertTrue(done.wait(timeout=2.0))
            self.assertIn(3, seen)
            self.assertNotIn(2, seen)
        finally:
            worker.close()
        self.assertTrue(pred.closed)

    def test_router_splits_open_prefix_and_flushes_suffix(self) -> None:
        pred = _FakePredictor()
        pred.split_idx = 2  # split after "YouTube"
        worker = AsyncSemanticWorker(pred)
        chunks: list[tuple[str, bool]] = []
        got_split = threading.Event()

        def _capture(e2e: str, _raw: str, is_final: bool) -> None:
            chunks.append((e2e, is_final))
            if not is_final:
                got_split.set()

        router = STTRouter()
        router.configure_streaming(
            on_stream_parts=_capture,
            stream_split="semantic",
        )
        router.set_semantic_worker(worker)
        try:
            router.handle(
                {
                    "type": "partial",
                    "raw": "Зайди на YouTube открой",
                    "e2e": "Зайди на YouTube открой",
                    "open": "Зайди на YouTube",
                    "tail": "открой",
                }
            )
            self.assertTrue(got_split.wait(timeout=2.0))
            router.handle(
                {
                    "type": "voice_end",
                    "raw": "Зайди на YouTube открой подписки",
                    "e2e": "Зайди на YouTube открой подписки",
                }
            )
            self.assertEqual(
                chunks,
                [("Зайди на YouTube", False), ("открой подписки", True)],
            )
        finally:
            worker.close()

    def test_router_ignores_stale_callback_after_voice_end(self) -> None:
        pred = _FakePredictor()
        pred.split_idx = 2
        pred.gate.clear()
        worker = AsyncSemanticWorker(pred)
        chunks: list[tuple[str, bool]] = []
        router = STTRouter()
        router.configure_streaming(
            on_stream_parts=lambda e2e, _raw, fin: chunks.append((e2e, fin)),
            stream_split="semantic",
        )
        router.set_semantic_worker(worker)
        try:
            router.handle(
                {
                    "type": "partial",
                    "raw": "Зайди на YouTube открой",
                    "e2e": "Зайди на YouTube открой",
                    "open": "Зайди на YouTube",
                    "tail": "открой",
                }
            )
            self.assertTrue(pred.started.wait(timeout=1.0))
            router.handle(
                {
                    "type": "voice_end",
                    "raw": "Зайди на YouTube открой подписки",
                    "e2e": "Зайди на YouTube открой подписки",
                }
            )
            pred.gate.set()
            time.sleep(0.05)
            self.assertEqual(chunks, [("Зайди на YouTube открой подписки", True)])
        finally:
            worker.close()

    def test_router_semantic_without_worker_falls_back_to_committed(self) -> None:
        chunks: list[tuple[str, bool]] = []
        router = STTRouter()
        router.configure_streaming(
            on_stream_parts=lambda e2e, _raw, fin: chunks.append((e2e, fin)),
            stream_split="semantic",
        )
        router.set_semantic_worker(None)
        router.handle(
            {
                "type": "partial",
                "raw": "Зайди на YouTube открой",
                "e2e": "Зайди на YouTube открой",
                "stable": "Зайди на",
            }
        )
        router.handle(
            {
                "type": "voice_end",
                "raw": "Зайди на YouTube открой",
                "e2e": "Зайди на YouTube открой",
            }
        )
        self.assertEqual(chunks, [("Зайди на", False), ("YouTube открой", True)])

    def test_tail_change_retriggers_semantic_split_and_barge_guard(self) -> None:
        from adapters.stt_text import BargeInDetector

        det = BargeInDetector()
        self.assertEqual(det.check("запусти почему ты на стоп поставил"), ("", False))
        self.assertEqual(det.check("put video on stop"), ("", False))
        det.reset()
        self.assertEqual(det.check("стоп"), ("стоп", True))

        pred = _FakePredictor()
        worker = AsyncSemanticWorker(pred)
        router = STTRouter()
        router.configure_streaming(on_stream_parts=lambda _e, _r, _f: None, stream_split="semantic")
        router.set_semantic_worker(worker)
        try:
            router.handle(
                {
                    "type": "partial",
                    "raw": "Открой YouTube",
                    "e2e": "Открой YouTube",
                    "open": "Открой YouTube",
                    "tail": "",
                }
            )
            time.sleep(0.03)
            router.handle(
                {
                    "type": "partial",
                    "raw": "Открой YouTube зайди",
                    "e2e": "Открой YouTube зайди",
                    "open": "Открой YouTube",
                    "tail": "зайди",
                }
            )
            time.sleep(0.05)
            self.assertGreaterEqual(len(pred.calls), 2)
        finally:
            worker.close()

    def test_voice_end_preserves_revised_words_after_stream_split(self) -> None:
        pred = _FakePredictor()
        pred.split_idx = 1  # emit "Ладно, забей,"
        worker = AsyncSemanticWorker(pred)
        chunks: list[tuple[str, bool]] = []
        got = threading.Event()

        def _capture_rev(e2e: str, _r: str, fin: bool) -> None:
            chunks.append((e2e, fin))
            if not fin:
                got.set()

        router = STTRouter()
        router.configure_streaming(on_stream_parts=_capture_rev, stream_split="semantic")
        router.set_semantic_worker(worker)
        try:
            router.handle(
                {
                    "type": "partial",
                    "raw": "Ладно, забей,",
                    "e2e": "Ладно, забей,",
                    "open": "Ладно, забей,",
                    "tail": "это",
                }
            )
            self.assertTrue(got.wait(timeout=2.0))
            router.handle(
                {
                    "type": "voice_end",
                    "raw": "Ладно, закрой это говнище.",
                    "e2e": "Ладно, закрой это говнище.",
                }
            )
            self.assertEqual(chunks[-1], ("закрой это говнище.", True))
        finally:
            worker.close()

        from adapters.stt_router import _align_emitted_offset

        # t=91.52 case: emitted "...что нужно", revised to "...нужно посмотреть музыку..."
        emitted = ["и", "здесь", "знаешь", "что", "нужно"]
        full = ["И", "здесь,", "знаешь,", "нужно", "посмотреть", "музыку..."]
        offset = _align_emitted_offset(full, emitted)
        self.assertEqual(" ".join(full[offset:]), "нужно посмотреть музыку...")


if __name__ == "__main__":
    unittest.main()
