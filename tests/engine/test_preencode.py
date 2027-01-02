"""Unit tests for `FramePreencoder` speculative background pre-encoding."""

from __future__ import annotations

import asyncio
import unittest

from adapters.basalt_proto import PreencodedMedia
from core.trace import TurnTrace
from engine.preencode import FramePreencoder
from engine.settle import ChangeFilter, SettlePlan, settle_desktop, wait_for_settled_frame


class _FakePreencodeInference:
    def __init__(self, delay_s: float = 0.01) -> None:
        self.delay_s = delay_s
        self.paths: list[str] = []

    async def preencode_image(
        self, path: str, *, cancel_event: asyncio.Event | None = None
    ) -> PreencodedMedia | None:
        self.paths.append(path)
        await asyncio.sleep(self.delay_s)
        if cancel_event is not None and cancel_event.is_set():
            return None
        return PreencodedMedia(media_handle=f"h-{path}", tokens=1296, encode_ms=10.0)


class TestFramePreencoder(unittest.TestCase):
    def test_schedule_and_await_matching(self) -> None:
        async def _run() -> None:
            inf = _FakePreencodeInference(delay_s=0.01)
            pre = FramePreencoder(inf, enabled=True)
            pre.schedule("frames/a.bmp")
            pre.schedule("frames/a.bmp")  # duplicate ignored
            res = await pre.await_if_matching("frames/a.bmp")
            self.assertEqual(res, PreencodedMedia("h-frames/a.bmp", 1296, 10.0))
            self.assertEqual(inf.paths, ["frames/a.bmp"])
            await pre.cancel_and_wait()

        asyncio.run(_run())

    def test_mismatch_cancels_and_disabled_is_noop(self) -> None:
        async def _run() -> None:
            inf = _FakePreencodeInference(delay_s=0.02)
            pre = FramePreencoder(inf, enabled=True)
            pre.schedule("frames/a.bmp")
            self.assertIsNone(await pre.await_if_matching("frames/b.bmp"))
            await pre.cancel_and_wait()

            disabled = FramePreencoder(inf, enabled=False)
            disabled.schedule("frames/c.bmp")
            self.assertIsNone(await disabled.await_if_matching("frames/c.bmp"))
            self.assertNotIn("frames/c.bmp", inf.paths)

        asyncio.run(_run())

    def test_await_for_turn_records_span_and_returns_media_url(self) -> None:
        async def _run() -> None:
            inf = _FakePreencodeInference(delay_s=0.005)
            pre = FramePreencoder(inf, enabled=True)
            pre.schedule("frames/x.cshm")
            tr = TurnTrace("T001")
            url = await pre.await_for_turn("frames/x.cshm", tr)
            self.assertEqual(url, "media://h-frames/x.cshm")
            self.assertTrue(any(s["name"] == "preencode_wait" for s in tr.spans))
            await pre.cancel_and_wait()

        asyncio.run(_run())

    def test_settle_early_encode_overlaps_debounce_and_reuses_frame(self) -> None:
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)
        class _F:
            changed: bool
            path: str | None = None
            changed_pct: float = 0.01

        class _Desk:
            def __init__(self) -> None:
                self.probes = 0
                self.encodes = 0

            def capture(self, **kw: object) -> _F:
                if kw.get("probe_only"):
                    self.probes += 1
                    return _F(changed=(self.probes == 1), changed_pct=0.01)
                self.encodes += 1
                return _F(changed=True, path=f"frames/f_{self.encodes}.cshm", changed_pct=0.01)

        async def _run() -> None:
            ready: list[str] = []
            desk = _Desk()
            plan = SettlePlan(
                initial_ms=0, max_wait_ms=100, poll_ms=10, debounce_ms=15, mode="first_change"
            )
            flt = ChangeFilter(min_diff_pct=0.0, on_frame_ready=ready.append)
            res = await settle_desktop(desk, asyncio.Event(), plan, change_filter=flt)  # type: ignore[arg-type]
            self.assertIsNotNone(res)
            self.assertEqual(desk.encodes, 1)
            self.assertEqual(ready, ["frames/f_1.cshm"])
            self.assertIsNotNone(wait_for_settled_frame)

        asyncio.run(_run())

    def test_settle_stabilize_emits_speculative_early_encode(self) -> None:
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)
        class _F:
            changed: bool
            path: str | None = None
            changed_pct: float = 0.2

        class _Desk:
            def __init__(self) -> None:
                self.probes = 0
                self.encodes = 0

            def capture(self, **kw: object) -> _F:
                if kw.get("probe_only"):
                    self.probes += 1
                    return _F(changed=(self.probes <= 2))
                self.encodes += 1
                return _F(changed=True, path=f"frames/s_{self.encodes}.cshm")

        async def _run() -> None:
            ready: list[str] = []
            desk = _Desk()
            plan = SettlePlan(
                initial_ms=0, max_wait_ms=100, poll_ms=5, debounce_ms=0, mode="stabilize"
            )
            flt = ChangeFilter(min_diff_pct=0.0, on_frame_ready=ready.append)
            res = await settle_desktop(desk, asyncio.Event(), plan, change_filter=flt)  # type: ignore[arg-type]
            self.assertIsNotNone(res)
            self.assertEqual(desk.encodes, 2)
            self.assertEqual(ready, ["frames/s_1.cshm", "frames/s_2.cshm"])

        asyncio.run(_run())

    def test_settle_stabilize_deadline_reuses_early_encode_without_reencoding(self) -> None:
        from dataclasses import dataclass

        @dataclass(frozen=True, slots=True)
        class _F:
            changed: bool
            path: str | None = None
            changed_pct: float = 0.2

        class _Desk:
            def __init__(self) -> None:
                self.encodes = 0

            def capture(self, **kw: object) -> _F:
                if kw.get("probe_only"):
                    return _F(changed=True)
                self.encodes += 1
                return _F(changed=True, path=f"frames/d_{self.encodes}.cshm")

        async def _run() -> None:
            ready: list[str] = []
            desk = _Desk()
            now = 0.0

            def clock() -> float:
                nonlocal now
                now += 15.0
                return now

            plan = SettlePlan(
                initial_ms=0, max_wait_ms=25, poll_ms=10, debounce_ms=0, mode="stabilize"
            )
            flt = ChangeFilter(min_diff_pct=0.0, on_frame_ready=ready.append)
            res = await settle_desktop(
                desk,  # type: ignore[arg-type]
                asyncio.Event(),
                plan,
                clock_ms=clock,
                change_filter=flt,
            )
            self.assertIsNotNone(res)
            self.assertEqual(desk.encodes, 1)
            self.assertEqual(ready, ["frames/d_1.cshm"])
            self.assertEqual(getattr(res, "path", None), "frames/d_1.cshm")

        asyncio.run(_run())

    def test_preencode_propagates_basalt_error_without_fallback(self) -> None:
        from adapters.basalt_proto import BasaltError

        class _Unpatched:
            async def preencode_image(self, _path: str, **_kw: object) -> PreencodedMedia | None:
                raise BasaltError("requires patched Basalt", status=404)

        async def _run() -> None:
            pre = FramePreencoder(_Unpatched())
            pre.schedule("frames/x.cshm")
            tr = TurnTrace(turn_id="1")
            with self.assertRaises(BasaltError):
                await pre.await_for_turn("frames/x.cshm", tr)

        asyncio.run(_run())
