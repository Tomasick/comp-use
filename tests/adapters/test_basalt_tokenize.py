"""Unit tests for `BasaltClient.resolve_think_close_token`."""

from __future__ import annotations

import unittest
from typing import Any, cast

import aiohttp

from adapters.basalt import BasaltClient


class _TokResponse:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status = status
        self._body = body

    async def __aenter__(self) -> _TokResponse:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return self._body


class _TokSession:
    def __init__(self, response: _TokResponse) -> None:
        self._response = response
        self.calls = 0
        self.last_payload: dict[str, Any] | None = None

    def post(self, _url: str, json: dict[str, Any] | None = None, **_kw: Any) -> _TokResponse:
        self.calls += 1
        self.last_payload = json
        return self._response


class BasaltTokenizeTest(unittest.IsolatedAsyncioTestCase):
    async def test_single_token_is_cached(self) -> None:
        fake = _TokSession(_TokResponse(200, {"tokens": [248069]}))
        client = BasaltClient(session=cast(aiohttp.ClientSession, fake))
        self.assertEqual(await client.resolve_think_close_token(), 248069)
        self.assertEqual(client.think_close_token_id, 248069)
        self.assertEqual(await client.resolve_think_close_token(), 248069)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(fake.last_payload, {"content": "</think>", "parse_special": True})

    async def test_multi_token_returns_none(self) -> None:
        fake = _TokSession(_TokResponse(200, {"tokens": [10, 20]}))
        client = BasaltClient(session=cast(aiohttp.ClientSession, fake))
        self.assertIsNone(await client.resolve_think_close_token())
        self.assertIsNone(client.think_close_token_id)

    async def test_http_error_returns_none(self) -> None:
        fake = _TokSession(_TokResponse(404, {}))
        client = BasaltClient(session=cast(aiohttp.ClientSession, fake))
        self.assertIsNone(await client.resolve_think_close_token())
        self.assertIsNone(client.think_close_token_id)


if __name__ == "__main__":
    unittest.main()
