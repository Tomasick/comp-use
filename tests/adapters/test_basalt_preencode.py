"""Unit tests for `BasaltClient.preencode_image` and `parse_preencode_response`."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any

from adapters.basalt import BasaltClient
from adapters.basalt_proto import PreencodedMedia, parse_preencode_response


class _FakeResp:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status = status
        self._body = body

    async def __aenter__(self) -> _FakeResp:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return self._body


class _FakeSession:
    def __init__(self, statuses: list[tuple[int, dict[str, Any]]]) -> None:
        self._statuses = list(statuses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResp:
        self.calls.append((url, dict(kwargs.get("json") or {})))
        status, body = self._statuses.pop(0)
        return _FakeResp(status, body)


class TestBasaltPreencode(unittest.TestCase):
    def test_parse_valid_and_invalid_responses(self) -> None:
        parsed = parse_preencode_response(
            {"media_handle": "ep-1-0", "tokens": 1296, "encode_ms": 28.5, "fit": [1536, 864]}
        )
        self.assertEqual(
            parsed,
            PreencodedMedia(media_handle="ep-1-0", tokens=1296, encode_ms=28.5, fit=(1536, 864)),
        )
        self.assertIsNone(parse_preencode_response({"media_handle": "", "tokens": 1296}))
        self.assertIsNone(parse_preencode_response({"media_handle": "x", "tokens": 0}))
        self.assertIsNone(parse_preencode_response("not-a-dict"))

    def test_preencode_image_success_and_404_disables(self) -> None:
        async def _run() -> None:
            fake = _FakeSession(
                [
                    (200, {"media_handle": "h-42", "tokens": 1296, "encode_ms": 24.0}),
                    (404, {"error": {"message": "not found"}}),
                ]
            )
            client = BasaltClient("http://127.0.0.1:8080", "qwen4", session=fake)  # type: ignore[arg-type]
            first = await client.preencode_image("frames/frame_0.bmp")
            self.assertEqual(first, PreencodedMedia("h-42", 1296, 24.0, None))
            self.assertTrue(fake.calls[0][0].endswith("/v1/vision/encode"))

            second = await client.preencode_image("frames/frame_1.bmp")
            self.assertIsNone(second)
            # Subsequent call skips HTTP entirely once endpoint is known missing.
            third = await client.preencode_image("frames/frame_2.bmp")
            self.assertIsNone(third)
            self.assertEqual(len(fake.calls), 2)

        asyncio.run(_run())
