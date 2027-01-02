"""Unit tests for idle confirm/pause filtering in `VoiceController`."""

from __future__ import annotations

import asyncio
import unittest

from app.voice import VoiceController
from engine.session import SessionResult


class _AnswerSession:
    def __init__(self) -> None:
        self.tasks: list[str] = []
        self.next_status = "done"

    def interrupt(self, reason: str = "interrupted") -> None:
        del reason

    def reset(self) -> None:
        pass

    def inject_speech(self, text: str) -> None:
        del text

    def drain_queued_speech(self) -> str:
        return ""

    async def run_task(
        self,
        task: str,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
        goal_anchor: str | None = None,
    ) -> SessionResult:
        del timeout_s, max_turns, goal_anchor
        self.tasks.append(task)
        return SessionResult(self.next_status, f"ran {task}", ())


class VoiceIdleFilterTest(unittest.IsolatedAsyncioTestCase):
    async def test_ignores_idle_confirm_unless_awaiting_answer(self) -> None:
        loop = asyncio.get_running_loop()
        fake = _AnswerSession()
        controller = VoiceController(fake, loop)

        # Idle confirm/pause without a preceding answer! turn must be ignored.
        controller.on_stream_chunk("Okay.", True)
        controller.on_stream_chunk("Sure.", True)
        controller.on_stream_chunk("Нет.", True)
        await asyncio.sleep(0)
        self.assertEqual(fake.tasks, [])

        # After an answer! question, a short confirmation reply passes through.
        fake.next_status = "answer"
        controller.on_stream_chunk("Удали файл", True)
        await asyncio.sleep(0)
        await controller.wait_idle()
        fake.next_status = "done"
        controller.on_stream_chunk("Okay.", True)
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertEqual(fake.tasks, ["Удали файл", "Okay."])

        # Once answered/done, subsequent idle confirm is ignored again.
        controller.on_stream_chunk("Okay.", True)
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertEqual(fake.tasks, ["Удали файл", "Okay."])


if __name__ == "__main__":
    unittest.main()
