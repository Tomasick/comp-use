"""Unit tests for multi-step periodic action-loop detection (`src/engine/loop_guard.py`)."""

from __future__ import annotations

import unittest

from engine.history_models import SCREEN_UNCHANGED_MARKER, HistoryTurn
from engine.loop_guard import canonicalize_action, detect_action_loop


def _turn(idx: int, reply: str, *, changed: bool = True, task_id: int = 1) -> HistoryTurn:
    stamp = "dt=0.2s" if changed else f"dt=0.2s {SCREEN_UNCHANGED_MARKER}"
    return HistoryTurn(f"f{idx}.bmp" if changed else None, "", stamp, reply, task_id=task_id)


class LoopGuardTest(unittest.TestCase):
    def test_canonicalize_buckets_clicks_and_scroll_direction(self) -> None:
        self.assertEqual(
            canonicalize_action("«click!380,516»"), canonicalize_action("«click!383,514»")
        )
        self.assertEqual(canonicalize_action("«scroll!-8,500,500»"), "scroll!down")
        self.assertEqual(canonicalize_action("«scroll!10,200,300»"), "scroll!up")
        self.assertEqual(canonicalize_action("«noop!»"), "noop!")

    def test_detects_six_step_periodic_cycle_with_changing_screen(self) -> None:
        cycle = [
            "«click!380,516»",
            "«click!380,516»",
            "«click!368,727»",
            "«scroll!-8,500,500»",
            '«key!ctrl,l>type!"example.com/builds?class=ranger">key!return»',
            '«key!ctrl,l>type!"example.com/builds?class=ranger">key!return»',
        ]
        turns = [_turn(i, r, changed=True) for i, r in enumerate([*cycle, *cycle])]
        hint = detect_action_loop(turns, frame_changed=True)
        self.assertIsNotNone(hint)
        self.assertIn("6-step action cycle", hint or "")

    def test_detects_jittered_two_step_click_cycle(self) -> None:
        seq = ["«click!380,516»", "«click!640,220»", "«click!383,514»", "«click!645,222»"]
        turns = [_turn(i, r, changed=True) for i, r in enumerate(seq)]
        self.assertIn("2-step action cycle", detect_action_loop(turns, frame_changed=True) or "")

    def test_detects_noop_streak_and_scroll_oscillation(self) -> None:
        two_noops = [_turn(0, "«noop!»"), _turn(1, "«noop!»")]
        self.assertIsNone(detect_action_loop(two_noops, frame_changed=True))
        three_noops = [*two_noops, _turn(2, "«noop!»")]
        self.assertIn(
            "consecutive «noop!»", detect_action_loop(three_noops, frame_changed=True) or ""
        )

        osc = [
            _turn(0, "«scroll!-8,500,500»"),
            _turn(1, "«scroll!10,500,500»"),
            _turn(2, "«scroll!-5,500,500»"),
            _turn(3, "«scroll!6,500,500»"),
        ]
        self.assertIn("2-step action cycle", detect_action_loop(osc, frame_changed=True) or "")

    def test_allows_monotonic_scroll_and_isolates_task_id(self) -> None:
        scrolling = [_turn(i, "«scroll!-8,500,500»", changed=True) for i in range(6)]
        self.assertIsNone(detect_action_loop(scrolling, frame_changed=True))

        # Same action repeated in a previous task must NOT trigger in a new task.
        cross = [
            _turn(0, "«click!380,516»", task_id=1),
            _turn(1, "«click!380,516»", task_id=1),
            _turn(2, "«click!380,516»", task_id=2),
        ]
        self.assertIsNone(detect_action_loop(cross, frame_changed=True))

    def test_detects_action_saturation_in_window(self) -> None:
        seq = [
            "«click!380,516»",
            "«click!100,100»",
            "«click!380,516»",
            "«click!200,200»",
            "«click!380,516»",
            "«click!300,300»",
            "«click!380,516»",
        ]
        turns = [_turn(i, r, changed=True) for i, r in enumerate(seq)]
        hint = detect_action_loop(turns, frame_changed=True) or ""
        self.assertIn("4x in the last", hint)
        self.assertIn("red (+) crosshair", hint)


if __name__ == "__main__":
    unittest.main()
