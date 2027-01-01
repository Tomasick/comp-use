"""Async CPU unit tests for `AsyncTtsService` and `TtsBridge`."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator

from adapters.tts.service import AsyncTtsService
from app.tts_bridge import TtsBridge
from core.hud_protocol import (
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudStateEvent,
    HudTaskResultEvent,
)
from engine.ports import SessionHooks


class _FakeBackend:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.started = False
        self.closed = False
        self.cancelled = 0
        self.calls: list[str] = []
        self._fail_once = fail_once

    async def start(self) -> None:
        self.started = True

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        self.calls.append(text)
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("transient tts error")
        yield b"\x01\x00" * 16
        await asyncio.sleep(0.01)
        yield b"\x02\x00" * 16

    def cancel_active(self) -> None:
        self.cancelled += 1

    async def close(self) -> None:
        self.closed = True


class _FakePlayer:
    def __init__(self) -> None:
        self.stopped = 0
        self.played: list[bytes] = []

    async def play_pcm_stream(
        self, chunks: AsyncIterator[bytes], *, sample_rate: int = 24000
    ) -> None:
        assert sample_rate == 24000
        parts = [chunk async for chunk in chunks]
        if parts:
            self.played.append(b"".join(parts))

    def stop(self) -> None:
        self.stopped += 1


class TtsServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_and_final_dedup(self) -> None:
        backend, player = _FakeBackend(), _FakePlayer()
        svc = AsyncTtsService(backend, player, language="ru")
        await svc.start()
        try:
            svc.on_answer_delta("Первое предложение готово. ", reset=True)
            svc.on_answer_final("Первое предложение готово. Второй хвост.")
            await svc.wait_idle(timeout_s=2.0)
            self.assertEqual(backend.calls, ["Первое предложение готово.", "Второй хвост."])
            self.assertEqual(len(player.played), 2)
        finally:
            await svc.close()
        self.assertTrue(backend.closed)

    async def test_cancel_drops_queue_and_stops_player(self) -> None:
        backend, player = _FakeBackend(), _FakePlayer()
        svc = AsyncTtsService(backend, player, language="ru")
        await svc.start()
        try:
            svc.on_answer_final("Первое длинное предложение.")
            svc.cancel()
            await svc.wait_idle(timeout_s=1.0)
            self.assertGreaterEqual(backend.cancelled, 1)
            self.assertGreaterEqual(player.stopped, 1)
        finally:
            await svc.close()

    async def test_backend_error_does_not_kill_loop(self) -> None:
        backend, player = _FakeBackend(fail_once=True), _FakePlayer()
        svc = AsyncTtsService(backend, player, language="ru")
        await svc.start()
        try:
            svc.on_answer_final("Первая фраза падает.")
            await svc.wait_idle(timeout_s=2.0)
            svc.on_answer_final("Вторая фраза работает.")
            await svc.wait_idle(timeout_s=2.0)
            self.assertEqual(len(player.played), 1)
        finally:
            await svc.close()

    async def test_bridge_routes_hud_events(self) -> None:
        backend, player = _FakeBackend(), _FakePlayer()
        svc = AsyncTtsService(backend, player, language="ru")
        await svc.start()
        seen: list[object] = []
        bridge = TtsBridge(svc, asyncio.get_running_loop())
        hooks = bridge.attach_session_hooks(SessionHooks(on_hud_event=seen.append))
        cb = hooks.on_hud_event
        assert cb is not None
        try:
            cb(HudStateEvent("thinking", turn=0, task="check"))
            cb(HudLlmDeltaEvent(channel="answer", delta="Всё готово успешно. ", reset=True))
            cb(HudTaskResultEvent(status="done", text="Всё готово успешно.", turns=1))
            await bridge.wait_idle(timeout_s=2.0)
            cb(HudTaskResultEvent(status="interrupted", text="stop", turns=1))
            cb(HudSessionResetEvent())
            self.assertEqual(len(seen), 5)
            self.assertEqual(backend.calls, ["Всё готово успешно."])
        finally:
            await bridge.close()


if __name__ == "__main__":
    unittest.main()
