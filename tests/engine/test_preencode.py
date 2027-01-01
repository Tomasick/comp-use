"""Unit tests for `FramePreencoder` speculative background pre-encoding."""

from __future__ import annotations

import asyncio
import unittest

from adapters.basalt_proto import PreencodedMedia
from engine.preencode import FramePreencoder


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
