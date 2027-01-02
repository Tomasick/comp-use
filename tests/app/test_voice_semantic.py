"""Unit tests for semantic Head 2 goal routing inside `VoiceController`."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import Sequence

from adapters.semantic import AsyncSemanticWorker
from app.voice import VoiceController
from app.voice_goal import VoiceGoalTracker
from core.semantic_types import GoalStatus, RouteDecision, RouteResult, SplitResult
from engine.ports import SessionResult


class _FakeRoutePredictor:
    def __init__(self, decision: RouteDecision) -> None:
        self.decision: RouteDecision = decision
        self.calls: list[tuple[GoalStatus, str, str]] = []

    def predict_split(self, open_words: Sequence[str], tail_words: Sequence[str]) -> SplitResult:
        return SplitResult(None, 0.0, 0.0)

    def predict_route(self, status: GoalStatus, goal_text: str, chunk_text: str) -> RouteResult:
        self.calls.append((status, goal_text, chunk_text))
        return RouteResult(self.decision, 0.95, 2.1)

    def close(self) -> None:
        pass


class _FakeSession:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.anchors: list[str | None] = []
        self.injected: list[str] = []
        self.interrupted: list[str] = []
        self.queued: list[str] = []
        self.reset_count = 0
        self.gate = asyncio.Event()
        self.gate.set()

    def interrupt(self, reason: str = "interrupted") -> None:
        self.interrupted.append(reason)
        self.gate.set()

    def reset(self) -> None:
        self.reset_count += 1

    def inject_speech(self, text: str) -> None:
        self.injected.append(text)

    def drain_queued_speech(self) -> str:
        text = " ".join(self.queued)
        self.queued.clear()
        return text

    async def run_task(
        self,
        task: str,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
        goal_anchor: str | None = None,
    ) -> SessionResult:
        self.started.append(task)
        self.anchors.append(goal_anchor)
        await self.gate.wait()
        return SessionResult(status="done", text="ok", turns=())


class VoiceSemanticRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_continue_after_done_reuses_goal_and_noise_drops(self) -> None:
        pred = _FakeRoutePredictor("CONTINUE_GOAL")
        worker = AsyncSemanticWorker(pred)
        try:
            fake = _FakeSession()
            tracker = VoiceGoalTracker(worker, idle_reset_s=300.0)
            goals: list[tuple[str, RouteDecision]] = []
            ctrl = VoiceController(fake, asyncio.get_running_loop(), goal_tracker=tracker)
            ctrl.set_goal_hooks(on_goal_start=lambda t, d: goals.append((t, d)))

            ctrl.on_stream_chunk("Зайди на YouTube", True, intent_text="Зайди на YouTube")
            await asyncio.sleep(0.05)
            await ctrl.wait_idle()
            self.assertEqual(goals, [("Зайди на YouTube", "CONTINUE_GOAL")])

            # Follow-up after done! sees DONE status and reuses CONTINUE_GOAL
            ctrl.on_stream_chunk("Открой подписки", True, intent_text="Открой подписки")
            await asyncio.sleep(0.05)
            await ctrl.wait_idle()
            self.assertEqual(pred.calls[1][0], "DONE")
            self.assertEqual(goals[1], ("Открой подписки", "CONTINUE_GOAL"))
            self.assertIn("Зайди на YouTube", fake.anchors[1] or "")

            # Noise drops silently
            pred.decision = "NOISE"
            ctrl.on_stream_chunk("вот", True, intent_text="вот")
            await asyncio.sleep(0.05)
            self.assertEqual(len(fake.started), 2)
        finally:
            worker.close()

    async def test_correct_goal_interrupts_and_stays_in_same_goal(self) -> None:
        pred = _FakeRoutePredictor("NEW_GOAL")
        worker = AsyncSemanticWorker(pred)
        try:
            fake = _FakeSession()
            fake.gate.clear()
            tracker = VoiceGoalTracker(worker, idle_reset_s=300.0)
            goals: list[tuple[str, RouteDecision]] = []
            ctrl = VoiceController(fake, asyncio.get_running_loop(), goal_tracker=tracker)
            ctrl.set_goal_hooks(on_goal_start=lambda t, d: goals.append((t, d)))

            ctrl.on_stream_chunk("Удали сообщение", True, intent_text="Удали сообщение")
            await asyncio.sleep(0.05)
            pred.decision = "CORRECT_GOAL"
            ctrl.on_stream_chunk("Нет, не это", True, intent_text="Нет, не это")
            await asyncio.sleep(0.05)
            await ctrl.wait_idle()
            self.assertTrue(fake.interrupted)
            self.assertEqual(
                goals, [("Удали сообщение", "NEW_GOAL"), ("Нет, не это", "CORRECT_GOAL")]
            )
        finally:
            worker.close()

    async def test_idle_timeout_resets_goal_status_to_none(self) -> None:
        now = [100.0]
        tracker = VoiceGoalTracker(None, idle_reset_s=10.0, clock_s=lambda: now[0])
        tracker.on_goal_dispatched("Зайди на YouTube", "NEW_GOAL")
        tracker.on_goal_finished("done", "ok")
        self.assertEqual(tracker.status, "DONE")
        now[0] = 115.0
        tracker.route_chunk("Открой телеграм", active=False, awaiting_answer=False)
        self.assertEqual(tracker.status, "NONE")
        self.assertEqual(tracker.goal_text, "")

    async def test_root_goal_survives_many_followups_and_skips_trivial_acks(self) -> None:
        tracker = VoiceGoalTracker(None, idle_reset_s=300.0)
        tracker.on_goal_dispatched("Найди хороший сервис для работы", "NEW_GOAL")
        for ack in ("Да.", "Угу", "Ок", "Всё.", "Да да"):
            tracker.on_goal_dispatched(ack, "CONTINUE_GOAL")
        self.assertEqual(tracker.root_goal, "Найди хороший сервис для работы")
        self.assertEqual(tracker.goal_text, "Найди хороший сервис для работы")
        tracker.on_goal_dispatched("Посмотри на форуме", "CONTINUE_GOAL")
        tracker.on_goal_dispatched("Нужна бесплатная версия", "CONTINUE_GOAL")
        tracker.on_goal_dispatched("С поддержкой Linux", "CONTINUE_GOAL")
        self.assertEqual(tracker.root_goal, "Найди хороший сервис для работы")
        self.assertTrue(tracker.goal_text.startswith("Найди хороший сервис для работы | "))
        self.assertIn("С поддержкой Linux", tracker.goal_text)
        self.assertNotIn("Посмотри на форуме", tracker.goal_text)
        tracker.on_goal_finished("done", "длинный ответ агента")
        self.assertNotIn("->", tracker.goal_text)
        tracker.on_goal_finished("answer", "уточняющий вопрос")
        self.assertIn("-> уточняющий вопрос", tracker.goal_text)

    async def test_same_utterance_clamps_new_goal_to_continue(self) -> None:
        pred = _FakeRoutePredictor("NEW_GOAL")
        worker = AsyncSemanticWorker(pred)
        try:
            fake = _FakeSession()
            fake.gate.clear()
            tracker = VoiceGoalTracker(worker, idle_reset_s=300.0)
            ctrl = VoiceController(fake, asyncio.get_running_loop(), goal_tracker=tracker)
            ctrl.on_stream_chunk("В новой вкладке нажми на Reddit", False)
            await asyncio.sleep(0.05)
            ctrl.on_stream_chunk("и перейди на Local Lama", True, same_utterance=True)
            await asyncio.sleep(0.05)
            self.assertEqual(fake.interrupted, [])
            self.assertEqual(fake.injected, ["и перейди на Local Lama"])
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
