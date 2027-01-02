"""Regression tests for voice intent classification prior to dual-head formatting."""

from __future__ import annotations

import asyncio
import unittest

from app.voice import VoiceController, build_voice_router
from engine.ports import SessionResult


class _StubSession:
    def __init__(self) -> None:
        self.interrupts: list[str] = []
        self.resets = 0
        self.tasks: list[str] = []

    def interrupt(self, reason: str = "interrupted") -> None:
        self.interrupts.append(reason)

    def reset(self) -> None:
        self.resets += 1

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
        return SessionResult("done", "ok", ())


class VoiceIntentOrderingTest(unittest.IsolatedAsyncioTestCase):
    async def test_voice_router_classifies_intent_before_dual_head_suffix(self) -> None:
        loop = asyncio.get_running_loop()
        fake = _StubSession()
        ctrl = VoiceController(fake, loop)
        router = build_voice_router(ctrl, None)
        router.handle({"type": "partial", "raw": "новая сесия", "e2e": "Новая сессия."})
        router.handle({"type": "voice_end", "raw": "новая сесия", "e2e": "Новая сессия."})
        router.handle({"type": "partial", "raw": "отлично спасиба", "e2e": "Отлично, спасибо."})
        router.handle({"type": "voice_end", "raw": "отлично спасиба", "e2e": "Отлично, спасибо."})
        await asyncio.sleep(0)
        await ctrl.wait_idle()
        self.assertEqual(fake.resets, 1)
        self.assertEqual(fake.tasks, [])

    async def test_english_voice_intents_confirm_pause_and_reset(self) -> None:
        from adapters.stt_stream import classify_speech_intent

        self.assertEqual(classify_speech_intent("new session"), "reset")
        self.assertEqual(classify_speech_intent("yes, thanks"), "confirm")
        self.assertEqual(classify_speech_intent("wait"), "correction_pause")
        self.assertEqual(classify_speech_intent("no hold on"), "correction_pause")


if __name__ == "__main__":
    unittest.main()
