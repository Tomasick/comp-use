"""Unit tests for static-frame capture deduplication across persistent tasks."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame, ExecResult
from core.trace import TurnTrace
from core.types import DEFAULT_IMAGE_TOKENS, HarnessConfig
from engine.history_models import HistoryTurn
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop, ScriptedInference


class _HashDedupDesktop(FakeDesktop):
    def __init__(self) -> None:
        super().__init__()
        self.force_calls: list[bool] = []
        self.dirty = False

    def capture(
        self,
        *,
        force: bool = False,
        probe_only: bool = False,
        encode_cached: bool = False,
        focus: tuple[int, int] | None = None,
        focus_radius: int = 16,
    ) -> CapturedFrame:
        del probe_only, encode_cached, focus, focus_radius
        self.force_calls.append(force)
        self.capture_count += 1
        changed = force or self.dirty or self.capture_count == 1
        self.dirty = False
        return CapturedFrame(
            path=f"frame_{self.capture_count}.bmp" if changed else None,
            changed=changed,
            taken_ms=4.0,
            pointer=(640, 360),
            monitor=self.monitor,
            box=self.box,
        )


class _CancelBeforeFirstInference:
    def __init__(self, fallback: ScriptedInference) -> None:
        self.session_id = fallback.session_id
        self._fallback = fallback
        self.cancel_next = False
        self.on_cancel: Any = None

    def new_session(self) -> str:
        return self._fallback.new_session()

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: TurnTrace | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        if self.cancel_next:
            self.cancel_next = False
            if self.on_cancel is not None:
                self.on_cancel()
            return
        async for delta in self._fallback.stream_chat(
            messages, options, cancel_event=cancel_event, trace=trace, timeout_s=timeout_s
        ):
            yield delta


class SessionCaptureDedupTest(unittest.IsolatedAsyncioTestCase):
    async def test_followup_task_on_static_screen_uses_force_false_and_skips_image(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        inference = ScriptedInference(
            [
                [d(text='«answer!"first"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"second"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))

        res1 = await session.run_task("Первый вопрос")
        res2 = await session.run_task("Второй вопрос")

        self.assertEqual(desktop.force_calls, [True, False])
        self.assertTrue(res1.turns[0].frame_changed)
        self.assertEqual(res1.traces[0]["meta"]["n_vis_tokens"], DEFAULT_IMAGE_TOKENS)
        self.assertFalse(res2.turns[0].frame_changed)
        self.assertEqual(res2.traces[0]["meta"]["n_vis_tokens"], 0)
        second_user = inference.calls[1][-1]["content"]
        self.assertIsInstance(second_user, str)
        self.assertIn("Screen unchanged since last frame.", second_user)

    async def test_reset_forces_full_frame_on_next_task(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        inference = ScriptedInference(
            [
                [d(text='«answer!"first"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"second"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))

        await session.run_task("Task 1")
        session.reset()
        res2 = await session.run_task("Task 2")

        self.assertEqual(desktop.force_calls, [True, True])
        self.assertTrue(res2.turns[0].frame_changed)

    async def test_prefill_cancelled_changed_frame_forces_next_capture(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        base = ScriptedInference(
            [
                [d(text='«answer!"first"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"third"»', finished=True, finish_reason="stop")],
            ]
        )
        inference = _CancelBeforeFirstInference(base)
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_cancel = lambda: session.interrupt("voice correction")

        await session.run_task("Task 1")
        desktop.dirty = True
        inference.cancel_next = True
        res2 = await session.run_task("Task 2")
        res3 = await session.run_task("Task 3")

        self.assertEqual(res2.status, "interrupted")
        self.assertEqual(desktop.force_calls, [True, False, True])
        self.assertTrue(res3.turns[0].frame_changed)

    async def test_discarded_changed_prefetch_forces_next_capture(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        inference = ScriptedInference(
            [
                [d(text='«answer!"first"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"second"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))

        await session.run_task("Task 1")
        session._prefetched_frame = CapturedFrame(
            path="p.bmp",
            changed=True,
            taken_ms=2.0,
            pointer=(640, 360),
            monitor=desktop.monitor,
            box=desktop.box,
        )
        session.interrupt("barge_in")
        res2 = await session.run_task("Task 2")

        self.assertEqual(desktop.force_calls, [True, True])
        self.assertTrue(res2.turns[0].frame_changed)

    async def test_interrupt_during_blocking_execute_does_not_deadlock_and_releases(self) -> None:
        import time

        class _SlowExecDesktop(_HashDedupDesktop):
            def __init__(self) -> None:
                super().__init__()
                self.started = asyncio.Event()
                self._loop = asyncio.get_running_loop()

            def execute(self, step: Any, *, typing_delay_ms: int = 0) -> ExecResult:
                del typing_delay_ms
                self.executed.append(step)
                self._loop.call_soon_threadsafe(self.started.set)
                time.sleep(0.03)
                return ExecResult()

        desktop = _SlowExecDesktop()
        inference = ScriptedInference(
            [[BasaltDelta(text="«click!100,200»", finished=True, finish_reason="stop")]]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        task = asyncio.create_task(session.run_task("Slow click"))
        await desktop.started.wait()
        t0 = time.perf_counter()
        session.interrupt("double_esc")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = await task
        self.assertLess(elapsed_ms, 20.0)
        self.assertEqual(res.status, "interrupted")
        self.assertEqual(desktop.released, 1)

    async def test_changed_prefetch_without_path_forces_fresh_capture(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        inference = ScriptedInference(
            [[d(text='«answer!"ok"»', finished=True, finish_reason="stop")]]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        session._prefetched_frame = CapturedFrame(
            path=None,
            changed=True,
            taken_ms=1.0,
            pointer=(640, 360),
            monitor=desktop.monitor,
            box=desktop.box,
            image_tokens=880,
        )
        res = await session.run_task("Check screen")
        self.assertEqual(res.status, "answer")
        self.assertEqual(desktop.force_calls, [True])
        self.assertGreater(res.traces[0]["meta"]["n_vis_tokens"], 0)

    async def test_changed_capture_without_path_retries_with_force(self) -> None:
        class _BlindOnceDesktop(_HashDedupDesktop):
            def capture(
                self,
                *,
                force: bool = False,
                probe_only: bool = False,
                encode_cached: bool = False,
                focus: tuple[int, int] | None = None,
                focus_radius: int = 16,
            ) -> CapturedFrame:
                del probe_only, encode_cached, focus, focus_radius
                self.force_calls.append(force)
                self.capture_count += 1
                if not force:
                    return CapturedFrame(
                        path=None,
                        changed=True,
                        taken_ms=1.0,
                        pointer=(640, 360),
                        monitor=self.monitor,
                        box=self.box,
                        image_tokens=880,
                    )
                return CapturedFrame(
                    path="forced.bmp",
                    changed=True,
                    taken_ms=2.0,
                    pointer=(640, 360),
                    monitor=self.monitor,
                    box=self.box,
                    image_tokens=880,
                )

        d = BasaltDelta
        desktop = _BlindOnceDesktop()
        inference = ScriptedInference(
            [[d(text='«answer!"ok"»', finished=True, finish_reason="stop")]]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        session.history.append(
            HistoryTurn("prev.bmp", "hi", "", '«answer!"prev"»', image_tier="full")
        )
        session._need_full_frame = False
        res = await session.run_task("Retry blind frame")
        self.assertEqual(res.status, "answer")
        self.assertEqual(desktop.force_calls, [False, True])
        self.assertEqual(res.traces[0]["meta"]["n_vis_tokens"], 880)

    async def test_rebake_or_full_fold_forces_full_frame_on_next_task(self) -> None:
        d = BasaltDelta
        desktop = _HashDedupDesktop()
        inference = ScriptedInference(
            [
                [d(text='«answer!"t1"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"t2"»', finished=True, finish_reason="stop")],
                [d(text='«answer!"t3"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        await session.run_task("Task 1")

        # After Level-3 rebake (0 turns -> live_image_count == 0), force=True is required.
        self.assertTrue(
            session.history.commit_rebake(session.history.version, session.history.baked_memory, [])
        )
        self.assertEqual(session.history.live_image_count(), 0)
        res2 = await session.run_task("Task 2")
        self.assertEqual(desktop.force_calls, [True, True])
        self.assertTrue(res2.turns[0].frame_changed)
        self.assertGreater(res2.traces[0]["meta"]["n_vis_tokens"], 0)

        # After Level-2 full fold (all images collapsed), force=True is required + prime gets True.
        folded = session.history.fold_turns_shadow(session.history.turns)
        self.assertTrue(session.history.commit_idle_compact(session.history.version, folded))
        self.assertEqual(session.history.live_image_count(), 0)
        seen_prime_force: list[bool] = []
        session._primer.on_voice_active = (  # type: ignore[method-assign]
            lambda active, *, task_active, need_full: seen_prime_force.append(
                bool(active and not task_active and need_full)
            )
        )
        session.notify_voice_active(True)
        self.assertEqual(seen_prime_force, [True])

        res3 = await session.run_task("Task 3")
        self.assertEqual(desktop.force_calls, [True, True, True])
        self.assertTrue(res3.turns[0].frame_changed)
        self.assertGreater(res3.traces[0]["meta"]["n_vis_tokens"], 0)

    async def test_repeat_click_with_noisy_bg_marks_screen_unchanged(self) -> None:
        d, base = BasaltDelta, FakeDesktop()
        mon, box = base.monitor, base.box
        kw_noise: dict[str, Any] = {"roi_changed": False, "changed_pct": 0.014}

        class _NoisyLoopDesktop(FakeDesktop):
            def capture(self, **kw: Any) -> CapturedFrame:
                if kw.get("probe_only"):
                    return CapturedFrame(None, True, 2.0, (90, 404), mon, box, **kw_noise)
                if kw.get("encode_cached"):
                    return CapturedFrame("e.bmp", True, 5.0, (90, 404), mon, box, **kw_noise)
                self.capture_count += 1
                ptr = (640, 360) if self.capture_count == 1 else (90, 404)
                return CapturedFrame(f"f{self.capture_count}.bmp", True, 5.0, ptr, mon, box)

        inf = ScriptedInference(
            [
                [d(text="«click!70,561»", finished=True, finish_reason="stop")],
                [d(text="«click!70,561»", finished=True, finish_reason="stop")],
                [d(text='«answer!"stopped"»', finished=True, finish_reason="stop")],
            ]
        )
        cfg = HarnessConfig(settle_ms=1, click_settle_ms=20, min_frame_diff_pct=0.03)
        res = await AgentSession(_NoisyLoopDesktop(), inf, config=cfg).run_task("Repeat click")
        self.assertEqual([t.frame_changed for t in res.turns], [True, True, False])
        self.assertEqual(res.traces[2]["meta"]["n_vis_tokens"], 0)
        self.assertIn("Screen unchanged since last frame.", inf.calls[2][-1]["content"])


if __name__ == "__main__":
    unittest.main()
