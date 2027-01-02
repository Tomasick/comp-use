"""Unit tests for periodic KV-cache-safe goal re-anchoring in turn stamps."""

from __future__ import annotations

import unittest

from adapters.desktop.types import CapturedFrame
from engine.history import ConversationHistory
from engine.history_models import HistoryBudget, HistoryTurn
from engine.thinking_policy import GOAL_REMINDER_EVERY, goal_reminder
from engine.turn_prep import StampState, build_turn_stamp
from tests.engine.test_session import FakeDesktop


class GoalAnchorTest(unittest.TestCase):
    def test_goal_reminder_cadence_and_sanitization(self) -> None:
        budget = HistoryBudget(max_context=32768, max_live_images=24, keep_recent_images=1)
        history = ConversationHistory("SYS", budget)
        task = 'Найди на форуме "свежую"  ссылку'

        # Turn 1 (pending_text non-empty) never adds a redundant goal reminder.
        self.assertIsNone(goal_reminder(history, task, task))
        for i in range(GOAL_REMINDER_EVERY - 1):
            history.append(
                HistoryTurn(f"f{i}.bmp", task if i == 0 else "", "s", "«scroll!-5»", task_id=1)
            )
            self.assertIsNone(goal_reminder(history, task, ""))

        # Turn 6 triggers reminder with sanitized quotes and collapsed spaces.
        history.append(HistoryTurn("f5.bmp", "", "s", "«scroll!-5»", task_id=1))
        self.assertEqual(goal_reminder(history, task, ""), "Найди на форуме 'свежую' ссылку")

        # Turn 1 of a new task resets the consecutive count.
        self.assertIsNone(goal_reminder(history, "новая задача", "новая задача"))
        history.append(HistoryTurn("f6.bmp", "новая задача", "s", "«click!1,2»", task_id=2))
        self.assertIsNone(goal_reminder(history, "новая задача", ""))

    def test_goal_reminder_fires_on_compaction_turn(self) -> None:
        budget = HistoryBudget(max_context=32768, max_live_images=4, keep_recent_images=1)
        history = ConversationHistory("SYS", budget)
        for i in range(4):
            history.append(
                HistoryTurn(f"f{i}.bmp", "goal" if i == 0 else "", "s", "«click!1,2»", task_id=1)
            )
        self.assertEqual(goal_reminder(history, "goal", ""), "goal")

    def test_build_turn_stamp_formats_goal_field(self) -> None:
        base = FakeDesktop()
        frame = CapturedFrame("f.bmp", True, 5.0, (500, 300), base.monitor, base.box)
        stamp = build_turn_stamp(
            frame, StampState(1000.0, 500.0, [], None, goal_reminder="find forum link")
        )
        self.assertEqual(stamp, 'dt=0.50s ptr=500,300 goal="find forum link"')


if __name__ == "__main__":
    unittest.main()
