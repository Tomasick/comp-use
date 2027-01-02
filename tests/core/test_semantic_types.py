"""Unit tests for Layer 0 semantic STT router contracts."""

from __future__ import annotations

import unittest

from core.semantic_types import (
    ROUTE_LABELS,
    SPLIT_TAIL_MARKER,
    RouteResult,
    SplitResult,
    format_route_input,
    format_route_pair,
    format_split_input,
    normalize_split_words,
)


class SemanticTypesTests(unittest.TestCase):
    def test_route_labels_order(self) -> None:
        self.assertEqual(ROUTE_LABELS, ("CONTINUE_GOAL", "CORRECT_GOAL", "NEW_GOAL", "NOISE"))

    def test_format_split_input(self) -> None:
        self.assertEqual(
            format_split_input(["Зайди", "на", "YouTube"], ["открой", "подписки"]),
            f"Зайди на YouTube {SPLIT_TAIL_MARKER} открой подписки",
        )
        self.assertEqual(format_split_input(["Зайди", "на", "YouTube"], []), "Зайди на YouTube")
        self.assertEqual(format_split_input([], ["открой"]), f"{SPLIT_TAIL_MARKER} открой")

    def test_format_route_input(self) -> None:
        self.assertEqual(
            format_route_input("ACTIVE", "зайди на YouTube", "открой подписки"),
            "[ACTIVE] зайди на YouTube [SEP] открой подписки",
        )
        self.assertEqual(
            format_route_input("NONE", "stale goal", "открой телеграм"),
            "[NONE] [SEP] открой телеграм",
        )
        self.assertEqual(
            format_route_input("ANSWER", "   ", "да"),
            "[ANSWER] [SEP] да",
        )

    def test_format_route_pair(self) -> None:
        self.assertEqual(
            format_route_pair("ACTIVE", "зайди на   YouTube", "открой подписки"),
            ("[ACTIVE] зайди на YouTube", "открой подписки"),
        )
        self.assertEqual(
            format_route_pair("NONE", "stale goal", "открой телеграм"),
            ("[NONE]", "открой телеграм"),
        )

    def test_result_dataclasses(self) -> None:
        sr = SplitResult(split_word_idx=2, confidence=0.91, latency_ms=4.2)
        rr = RouteResult(decision="CONTINUE_GOAL", confidence=0.88, latency_ms=3.7)
        self.assertEqual(sr.split_word_idx, 2)
        self.assertEqual(rr.decision, "CONTINUE_GOAL")

    def test_normalize_split_words_preserves_length(self) -> None:
        raw = ["Открой", "YouTube,", "зайди", "«сюда»...", "—"]
        norm = normalize_split_words(raw)
        self.assertEqual(len(norm), len(raw))
        self.assertEqual(norm, ["открой", "youtube", "зайди", "сюда", "—"])


if __name__ == "__main__":
    unittest.main()
