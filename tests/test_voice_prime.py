"""Unit tests for speculative VAD screen priming (`VoiceScreenPrimer`)."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame, ExecResult
from core.types import HarnessConfig, LetterboxSpec, MonitorGeometry, RilStep
from engine.history import ConversationHistory
from engine.input_guard import BridgeInputGuard
from engine.voice_prime import PrimeDeps, VoiceScreenPrimer


class _FakeDesktop:
    def __init__(self) -> None:
        self.mon = MonitorGeometry("DP-1", 1920, 1080)
        self.box = LetterboxSpec(1536, 864, 1536, 864, 0, 0, scale=0.8)
        self.probe_changed = False
        self.capture_changed = True
        self.calls: list[bool] = []

    def refresh_monitors(self) -> tuple[MonitorGeometry, LetterboxSpec]:
        return self.mon, self.box

    def capture(
        self,
        *,
        force: bool = False,
        probe_only: bool = False,
        encode_cached: bool = False,
        focus: tuple[int, int] | None = None,
        focus_radius: int = 16,
    ) -> CapturedFrame:
        del force, encode_cached, focus, focus_radius
        self.calls.append(probe_only)
        changed = self.probe_changed if probe_only else self.capture_changed
        path = "shm/frame_000001.bmp" if (changed and not probe_only) else None
        return CapturedFrame(path, changed, 3.0, (500, 500), self.mon, self.box)

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        del step, typing_delay_ms
        return ExecResult()

    def release_all(self) -> None:
        return None


class _FakeInference:
    def __init__(self) -> None:
        self.session_id = "s-1"
        self.requests: list[tuple[list[dict[str, Any]], BasaltRequestOptions]] = []

    def new_session(self) -> str:
        self.session_id = "s-2"
        return self.session_id

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: Any = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        del trace, timeout_s
        self.requests.append((messages, options))
        if cancel_event is not None and cancel_event.is_set():
            return
        yield BasaltDelta(text="«noop!»", finished=True, finish_reason="stop")


class VoicePrimeTests(unittest.IsolatedAsyncioTestCase):
    def _make_primer(
        self, *, enabled: bool = True
    ) -> tuple[VoiceScreenPrimer, _FakeDesktop, _FakeInference, ConversationHistory, list[str]]:
        history = ConversationHistory("sys")
        desktop = _FakeDesktop()
        inf = _FakeInference()
        guard = BridgeInputGuard(desktop)
        events: list[str] = []
        clock = [10.0]
        cfg = HarnessConfig(voice_prime=enabled, effort="low")
        primer = VoiceScreenPrimer(
            PrimeDeps(history, inf, desktop, guard, cfg),
            clock_s=lambda: clock[0],
            on_event=events.append,
        )
        return primer, desktop, inf, history, events

    async def test_primes_on_vad_start_and_reuses_unchanged_frame(self) -> None:
        primer, desktop, inf, _history, events = self._make_primer()
        primer.on_voice_active(True, task_active=False, need_full=True)
        await asyncio.sleep(0.15)
        self.assertEqual(len(inf.requests), 1)
        self.assertEqual(inf.requests[0][1].max_tokens, 1)
        self.assertEqual(inf.requests[0][1].effort, "low")
        self.assertIn("voice_prime_ready", events)

        desktop.probe_changed = False
        reused = await primer.take_primed_frame()
        self.assertIsNotNone(reused)
        assert reused is not None
        self.assertEqual(reused.path, "shm/frame_000001.bmp")
        self.assertEqual(desktop.calls, [False, True])

    async def test_drops_primed_frame_when_screen_changed_or_history_mutated(self) -> None:
        primer, desktop, _inf, _history, _events = self._make_primer()
        primer.on_voice_active(True, task_active=False, need_full=True)
        await asyncio.sleep(0.15)
        desktop.probe_changed = True
        self.assertIsNone(await primer.take_primed_frame())

    async def test_skips_when_task_active_or_disabled(self) -> None:
        primer, desktop, inf, _history, _events = self._make_primer()
        primer.on_voice_active(True, task_active=True, need_full=True)
        await asyncio.sleep(0.12)
        self.assertEqual(inf.requests, [])
        self.assertEqual(desktop.calls, [])

        primer_off, desktop_off, inf_off, _h2, _e2 = self._make_primer(enabled=False)
        primer_off.on_voice_active(True, task_active=False, need_full=True)
        await asyncio.sleep(0.12)
        self.assertEqual(inf_off.requests, [])
        self.assertEqual(desktop_off.calls, [])

    async def test_awaits_in_flight_warming_prime_instead_of_cancelling(self) -> None:
        class _SlowInference(_FakeInference):
            async def stream_chat(
                self,
                messages: list[dict[str, Any]],
                options: BasaltRequestOptions,
                *,
                cancel_event: asyncio.Event | None = None,
                trace: Any = None,
                timeout_s: float | None = None,
            ) -> AsyncIterator[BasaltDelta]:
                del trace, timeout_s
                self.requests.append((messages, options))
                await asyncio.sleep(0.12)
                if cancel_event is not None and cancel_event.is_set():
                    return
                yield BasaltDelta(text="«noop!»", finished=True, finish_reason="stop")

        history = ConversationHistory("sys")
        desktop = _FakeDesktop()
        inf = _SlowInference()
        guard = BridgeInputGuard(desktop)
        events: list[str] = []
        primer = VoiceScreenPrimer(
            PrimeDeps(history, inf, desktop, guard, HarnessConfig(voice_prime=True, effort="low")),
            clock_s=lambda: 10.0,
            on_event=events.append,
        )
        primer.on_voice_active(True, task_active=False, need_full=True)
        await asyncio.sleep(0.11)  # past 80ms debounce, mid-stream inside _warm_frame()
        reused = await primer.take_primed_frame()
        self.assertIsNotNone(reused)
        assert reused is not None
        self.assertEqual(reused.path, "shm/frame_000001.bmp")
        self.assertIn("voice_prime_ready", events)
