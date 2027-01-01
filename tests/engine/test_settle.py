"""Unit tests for action-aware cancellable settle timing (`src/engine/settle.py`)."""

from __future__ import annotations

import asyncio
import time
import unittest
from dataclasses import dataclass

from core.types import HarnessConfig
from engine.pacer import SettlePlan
from engine.settle import (
    FAST_EXIT_DIFF_PCT,
    ChangeFilter,
    cancellable_sleep,
    compute_settle_plan,
    cursor_did_move,
    is_significant_change,
    settle_desktop,
    wait_for_settled_frame,
)


@dataclass(slots=True)
class _FakeFrame:
    seq: int
    changed: bool
    changed_pct: float | None = None
    roi_changed: bool | None = None
    pointer: tuple[int, int] | None = None
    path: str | None = None
    thumb_path: str | None = None


class SettleTimingTest(unittest.IsolatedAsyncioTestCase):
    def test_compute_settle_plan_by_action_kind(self) -> None:
        cfg = HarnessConfig(
            settle_ms=25,
            click_settle_ms=160,
            move_settle_ms=120,
            scroll_settle_ms=260,
            nav_settle_ms=260,
            noop_wait_ms=350,
        )
        self.assertEqual(compute_settle_plan("«zoom!100,200»", cfg).mode, "fixed")
        self.assertEqual(compute_settle_plan("«key!alt,left»", cfg).max_wait_ms, 260)
        self.assertEqual(compute_settle_plan("«key!ctrl,w»", cfg).max_wait_ms, 260)
        self.assertEqual(compute_settle_plan('«type!"pinterest.com\\n"»', cfg).max_wait_ms, 260)
        self.assertEqual(compute_settle_plan("«right!10,20»", cfg).max_wait_ms, 160)
        self.assertEqual(compute_settle_plan("«key!esc»", cfg).max_wait_ms, 260)
        self.assertEqual(compute_settle_plan("«key!escape»", cfg).max_wait_ms, 260)
        self.assertEqual(compute_settle_plan("«scroll!-3»", cfg).mode, "stabilize")
        self.assertEqual(compute_settle_plan("«drag!10,10,50,50»", cfg).mode, "stabilize")
        self.assertEqual(compute_settle_plan('«type!"hello"»', cfg).mode, "first_change")

        nav_plan = compute_settle_plan("«key!return»", cfg)
        self.assertGreater(nav_plan.poll_ms, 0)
        self.assertEqual((nav_plan.mode, nav_plan.max_wait_ms), ("first_change", 260))
        noop_plan = compute_settle_plan("«noop!»", cfg)
        self.assertGreater(noop_plan.poll_ms, 0)
        self.assertEqual((noop_plan.mode, noop_plan.max_wait_ms), ("first_change", 350))
        click_plan = compute_settle_plan("«click!10,20»", cfg)
        self.assertEqual(
            (click_plan.mode, click_plan.initial_ms, click_plan.max_wait_ms),
            ("first_change", 80, 160),
        )

        disabled = HarnessConfig(settle_ms=0)
        self.assertEqual(compute_settle_plan("«noop!»", disabled).max_wait_ms, 0)
        self.assertEqual(compute_settle_plan("«key!return»", disabled).max_wait_ms, 0)
        self.assertEqual(compute_settle_plan("«click!10,20»", disabled).max_wait_ms, 0)

    async def test_cancellable_sleep_wakes_immediately_on_cancel(self) -> None:
        cancel = asyncio.Event()

        async def _trigger() -> None:
            await asyncio.sleep(0.005)
            cancel.set()

        t0 = time.perf_counter()
        task = asyncio.create_task(_trigger())
        await cancellable_sleep(cancel, 500)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        await task
        self.assertLess(elapsed_ms, 100.0)

    async def test_wait_for_settled_frame_polls_early_and_debounces(self) -> None:
        cancel = asyncio.Event()
        frames = iter([_FakeFrame(1, False), _FakeFrame(2, True), _FakeFrame(3, True)])
        calls = 0

        def _cap() -> _FakeFrame:
            nonlocal calls
            calls += 1
            return next(frames)

        plan = compute_settle_plan("«key!return»", HarnessConfig(settle_ms=40, nav_settle_ms=260))
        res = await wait_for_settled_frame(_cap, cancel, plan)
        assert res is not None
        self.assertEqual((res.seq, res.changed, calls), (3, True, 3))

    async def test_wait_for_settled_frame_timeout_returns_static_frame(self) -> None:
        cancel = asyncio.Event()
        now = 0.0

        def _clock() -> float:
            nonlocal now
            now += 100.0
            return now

        static = _FakeFrame(9, False)
        plan = compute_settle_plan("«noop!»", HarnessConfig(settle_ms=40, noop_wait_ms=150))
        res = await wait_for_settled_frame(lambda: static, cancel, plan, clock_ms=_clock)
        self.assertIs(res, static)

        cancel.set()
        self.assertIsNone(await wait_for_settled_frame(lambda: static, cancel, plan))

    async def test_wait_for_settled_frame_stabilize_returns_last_changed_and_caps(self) -> None:
        cancel = asyncio.Event()
        frames = iter([_FakeFrame(1, True), _FakeFrame(2, True), _FakeFrame(3, False)])
        plan = compute_settle_plan("«scroll!-2»", HarnessConfig(settle_ms=5, scroll_settle_ms=260))
        res = await wait_for_settled_frame(lambda: next(frames), cancel, plan)
        assert res is not None
        self.assertEqual((res.seq, res.changed), (2, True))

        # Instant scroll (already static on first poll) returns immediately.
        static = _FakeFrame(10, False)
        res_static = await wait_for_settled_frame(lambda: static, cancel, plan)
        self.assertIs(res_static, static)

        # Continuously changing frame (e.g. playing video) stops at max_wait_ms and returns latest.
        now = 0.0
        seq = 0

        def _clock() -> float:
            nonlocal now
            now += 100.0
            return now

        def _always_changed() -> _FakeFrame:
            nonlocal seq
            seq += 1
            return _FakeFrame(seq, True)

        res_cap = await wait_for_settled_frame(_always_changed, cancel, plan, clock_ms=_clock)
        assert res_cap is not None
        self.assertTrue(res_cap.changed)
        self.assertGreaterEqual(res_cap.seq, 1)

    async def test_probe_only_first_change_encodes_once(self) -> None:
        cancel = asyncio.Event()
        probes = iter([_FakeFrame(1, False), _FakeFrame(2, True), _FakeFrame(3, True)])
        counts = [0, 0]

        def _probe() -> _FakeFrame:
            counts[0] += 1
            return next(probes)

        def _encode() -> _FakeFrame:
            counts[1] += 1
            return _FakeFrame(99, True)

        plan_nav = compute_settle_plan(
            "«key!return»", HarnessConfig(settle_ms=1, nav_settle_ms=150)
        )
        res = await wait_for_settled_frame(
            _encode, cancel, plan_nav, probe_fn=_probe, encode_cached_fn=_encode
        )
        assert res is not None
        self.assertEqual((res.seq, counts), (99, [3, 1]))

    async def test_probe_only_stabilize_encodes_once_and_skips_static(self) -> None:
        cancel = asyncio.Event()
        probes = iter([_FakeFrame(1, True), _FakeFrame(2, True), _FakeFrame(3, False)])
        counts = [0, 0]

        def _probe() -> _FakeFrame:
            counts[0] += 1
            return next(probes)

        def _encode() -> _FakeFrame:
            counts[1] += 1
            return _FakeFrame(99, True)

        plan = compute_settle_plan("«scroll!-3»", HarnessConfig(settle_ms=1, scroll_settle_ms=150))
        res = await wait_for_settled_frame(
            _encode, cancel, plan, probe_fn=_probe, encode_cached_fn=_encode
        )
        assert res is not None
        self.assertEqual((res.seq, counts), (99, [3, 1]))

        counts[1] = 0
        res_static = await wait_for_settled_frame(
            _encode, cancel, plan, probe_fn=lambda: _FakeFrame(10, False), encode_cached_fn=_encode
        )
        assert res_static is not None
        self.assertEqual((res_static.changed, counts[1]), (False, 0))

    async def test_fast_exit_diff_pct_threshold_boundary(self) -> None:
        plan = SettlePlan(
            initial_ms=0, max_wait_ms=200, poll_ms=20, debounce_ms=10, mode="first_change"
        )
        below_counts = [0, 0]

        def _probe_below() -> _FakeFrame:
            below_counts[0] += 1
            return _FakeFrame(below_counts[0], True, changed_pct=FAST_EXIT_DIFF_PCT - 0.001)

        def _encode_below() -> _FakeFrame:
            below_counts[1] += 1
            return _FakeFrame(99, True, changed_pct=FAST_EXIT_DIFF_PCT - 0.001)

        res_below = await wait_for_settled_frame(
            _encode_below,
            asyncio.Event(),
            plan,
            probe_fn=_probe_below,
            encode_cached_fn=_encode_below,
        )
        assert res_below is not None
        self.assertEqual(below_counts, [2, 1])

        at_counts = [0, 0]

        def _probe_at() -> _FakeFrame:
            at_counts[0] += 1
            return _FakeFrame(at_counts[0], True, changed_pct=FAST_EXIT_DIFF_PCT)

        def _encode_at() -> _FakeFrame:
            at_counts[1] += 1
            return _FakeFrame(100, True, changed_pct=FAST_EXIT_DIFF_PCT)

        res_at = await wait_for_settled_frame(
            _encode_at,
            asyncio.Event(),
            plan,
            probe_fn=_probe_at,
            encode_cached_fn=_encode_at,
        )
        assert res_at is not None
        self.assertEqual(at_counts, [1, 1])

    def test_cursor_did_move_and_is_significant_change(self) -> None:
        self.assertFalse(cursor_did_move(None, (10, 20)))
        self.assertFalse(cursor_did_move((10, 20), (12, 19)))
        self.assertTrue(cursor_did_move((10, 20), (13, 20)))
        self.assertFalse(is_significant_change(_FakeFrame(1, False, 1.0, True)))
        self.assertTrue(is_significant_change(_FakeFrame(1, True, 0.007, False), cursor_moved=True))
        self.assertTrue(is_significant_change(_FakeFrame(1, True, 0.007, True)))
        self.assertFalse(is_significant_change(_FakeFrame(1, True, 0.014, False)))
        self.assertTrue(is_significant_change(_FakeFrame(1, True, 0.03, False)))
        self.assertTrue(is_significant_change(_FakeFrame(1, True, 0.007, None)))
        self.assertTrue(is_significant_change(_FakeFrame(1, True, None, False)))

    async def test_settle_desktop_filters_noisy_roi_and_skips_encode(self) -> None:
        encoded = 0

        class _NoisyDesktop:
            def capture(self, **kwargs: object) -> _FakeFrame:
                nonlocal encoded
                if kwargs.get("encode_cached"):
                    encoded += 1
                    return _FakeFrame(99, True, 0.014, False, (50, 50), "x.bmp", "t.bmp")
                return _FakeFrame(1, True, 0.014, False, (50, 50))

        now = 0.0

        def _clock() -> float:
            nonlocal now
            now += 100.0
            return now

        plan = compute_settle_plan("«click!50,50»", HarnessConfig(settle_ms=1, click_settle_ms=50))
        flt = ChangeFilter(min_diff_pct=0.03, last_sent_pointer=(50, 50), focus_radius=32)
        res = await settle_desktop(
            _NoisyDesktop(),  # type: ignore[arg-type]
            asyncio.Event(),
            plan,
            clock_ms=_clock,
            focus=(50, 50),
            change_filter=flt,
        )
        assert res is not None
        self.assertFalse(res.changed)
        self.assertIsNone(res.path)
        self.assertEqual(encoded, 0)


if __name__ == "__main__":
    unittest.main()
