"""Unit tests for the Basalt async HTTP/SSE client (no GPU or live server needed)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import aiohttp

from adapters.basalt import BasaltClient
from adapters.basalt_log import BasaltEngineLogTailer
from adapters.basalt_proto import (
    BasaltError,
    BasaltRequestOptions,
    build_chat_payload,
    event_to_delta,
    parse_sse_line,
)
from core.trace import TurnTrace


class _FakeStreamContent:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self._lines:
            yield line


class _FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        json_body: dict[str, Any] | None = None,
        lines: list[bytes] | None = None,
        text_body: str = "",
    ) -> None:
        self.status = status
        self._json_body = json_body or {}
        self.content = _FakeStreamContent(lines or [])
        self._text_body = text_body
        self.closed = False

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.closed = True

    async def json(self) -> dict[str, Any]:
        return self._json_body

    async def text(self) -> str:
        return self._text_body

    def close(self) -> None:
        self.closed = True


class _FakeHttpSession:
    def __init__(self, responses: dict[str, _FakeResponse]) -> None:
        self._responses = responses
        self.requests: list[tuple[str, str, dict[str, Any], dict[str, str]]] = []

    def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResponse:
        self.requests.append(("GET", url, {}, headers or {}))
        return self._responses[url]

    def post(
        self,
        url: str,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        **kw: Any,
    ) -> _FakeResponse:
        data, raw_json = kw.get("data"), kw.get("json")
        parsed: dict[str, Any] = (
            json.loads(data.decode("utf-8"))
            if isinstance(data, bytes)
            else (raw_json if isinstance(raw_json, dict) else (json_body or {}))
        )
        self.requests.append(("POST", url, parsed, headers or {}))
        if url not in self._responses and url.endswith("/tokenize"):
            return _FakeResponse(json_body={"tokens": [248069]})
        return self._responses[url]


class BasaltClientTest(unittest.IsolatedAsyncioTestCase):
    def test_parse_sse_line_and_event_to_delta(self) -> None:
        self.assertIsNone(parse_sse_line(b""))
        self.assertIsNone(parse_sse_line(b": heartbeat"))
        self.assertEqual(parse_sse_line(b"data: [DONE]\n"), "done")
        raw = (
            b'data: {"choices":[{"delta":{"reasoning_content":"ok","content":"hi"},'
            b'"finish_reason":null}]}'
        )
        ev = parse_sse_line(raw)
        assert isinstance(ev, dict)
        delta = event_to_delta(ev)
        assert delta is not None
        self.assertEqual(delta.reasoning, "ok")
        self.assertEqual(delta.text, "hi")
        self.assertFalse(delta.finished)

        with self.assertRaises(BasaltError):
            parse_sse_line(b'data: {"error":{"message":"boom"}}')

    def test_build_chat_payload_handles_grammar_and_effort(self) -> None:
        opts = BasaltRequestOptions(max_tokens=128, effort="off", grammar='root ::= "«noop!»"')
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "f.bmp"}}]}]
        payload = build_chat_payload("qwen4", "sess-1", msgs, opts)
        self.assertEqual(payload["session_id"], "sess-1")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertFalse(payload["enable_thinking"])
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["grammar"], 'root ::= "«noop!»"')

        think_opts = BasaltRequestOptions(effort="low", grammar=None, reasoning_budget_tokens=128)
        p2 = build_chat_payload("qwen4", "sess-2", msgs, think_opts)
        self.assertTrue(p2["enable_thinking"])
        self.assertEqual(p2["reasoning_effort"], "low")
        self.assertEqual(p2["reasoning_budget_tokens"], 128)
        self.assertNotIn("grammar", p2)
        self.assertNotIn("reasoning_budget_tokens", payload)
        zero_opts = BasaltRequestOptions(effort="low", reasoning_budget_tokens=0)
        self.assertNotIn(
            "reasoning_budget_tokens", build_chat_payload("qwen4", "sess-3", msgs, zero_opts)
        )

    def test_build_chat_payload_sampling_and_penalties(self) -> None:
        msgs = [{"role": "user", "content": "hi"}]
        neutral = build_chat_payload("qwen4", "s0", msgs, BasaltRequestOptions())
        for key in (
            "thinking_temperature",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "penalty_last_n",
        ):
            self.assertNotIn(key, neutral)

        off_think = build_chat_payload(
            "qwen4",
            "s1",
            msgs,
            BasaltRequestOptions(
                effort="off",
                thinking_temperature=0.6,
                frequency_penalty=0.25,
                presence_penalty=0.1,
                repetition_penalty=1.05,
                penalty_last_n=128,
            ),
        )
        self.assertNotIn("thinking_temperature", off_think)
        self.assertEqual(
            (off_think["frequency_penalty"], off_think["presence_penalty"]), (0.25, 0.1)
        )
        self.assertEqual(
            (off_think["repetition_penalty"], off_think["penalty_last_n"]), (1.05, 128)
        )
        on_opts = BasaltRequestOptions(
            effort="low", thinking_temperature=0.6, frequency_penalty=0.25
        )
        on_think = build_chat_payload("qwen4", "s2", msgs, on_opts)
        self.assertEqual(
            (on_think["thinking_temperature"], on_think["frequency_penalty"]), (0.6, 0.25)
        )
        self.assertEqual(on_think["penalty_last_n"], 64)
        self.assertNotIn("logit_bias", on_think)
        b_opts = BasaltRequestOptions(effort="low", logit_bias={"151668": 100.0})
        self.assertEqual(
            build_chat_payload("qwen4", "s3", msgs, b_opts)["logit_bias"], {"151668": 100.0}
        )

    async def test_stream_chat_pins_session_and_drains_usage(self) -> None:
        url = "http://127.0.0.1:8080/v1/chat/completions"
        lines = [
            (
                b'data: {"choices":[{"delta":{"content":"\xc2\xabclick!10,20"},'
                b'"finish_reason":null}]}\n'
            ),
            b'data: {"choices":[{"delta":{"content":"\xc2\xbb"},"finish_reason":"stop"}]}\n',
            (
                b'data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":6,'
                b'"prompt_tokens_details":{"cached_tokens":1150}}}\n'
            ),
            b"data: [DONE]\n",
        ]
        resp = _FakeResponse(lines=lines)
        fake = _FakeHttpSession({url: resp})
        client = BasaltClient(session_id="pin-42", session=cast(aiohttp.ClientSession, fake))
        opts = BasaltRequestOptions()
        deltas = [d async for d in client.stream_chat([{"role": "user", "content": "hi"}], opts)]
        self.assertTrue(resp.closed)
        self.assertEqual("".join(d.text for d in deltas), "«click!10,20»")
        self.assertEqual(deltas[-1].cached_tokens, 1150)
        self.assertEqual(deltas[-1].prompt_tokens, 1200)
        _, _, _, headers = fake.requests[0]
        self.assertEqual(headers["x-session-conversations"], "1")
        self.assertEqual(headers["x-session-id"], "pin-42")

    async def test_stream_chat_cancels_cleanly_on_cancel_event(self) -> None:
        url = "http://127.0.0.1:8080/v1/chat/completions"
        lines = [
            b'data: {"choices":[{"delta":{"content":"\xc2\xabclick!1,2"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":"\xc2\xbb"},"finish_reason":"stop"}]}\n',
            b"data: [DONE]\n",
        ]
        resp = _FakeResponse(lines=lines)
        fake = _FakeHttpSession({url: resp})
        client = BasaltClient(session=cast(aiohttp.ClientSession, fake))
        cancel = asyncio.Event()

        got: list[str] = []
        async for delta in client.stream_chat([], BasaltRequestOptions(), cancel_event=cancel):
            got.append(delta.text)
            cancel.set()

        self.assertEqual(got, ["«click!1,2"])
        self.assertTrue(resp.closed)

    async def test_stream_chat_timeout_and_cancel_before_first_byte(self) -> None:
        class _SlowEnterResponse(_FakeResponse):
            async def __aenter__(self) -> _FakeResponse:
                await asyncio.sleep(0.5)
                return self

        url = "http://127.0.0.1:8080/v1/chat/completions"
        fake_t = _FakeHttpSession({url: _SlowEnterResponse()})
        client_t = BasaltClient(session=cast(aiohttp.ClientSession, fake_t))
        with self.assertRaises(TimeoutError):
            _ = [d async for d in client_t.stream_chat([], BasaltRequestOptions(), timeout_s=0.05)]

        fake_c = _FakeHttpSession({url: _SlowEnterResponse()})
        client_c = BasaltClient(session=cast(aiohttp.ClientSession, fake_c))
        cancel = asyncio.Event()
        asyncio.get_running_loop().call_later(0.03, cancel.set)
        deltas = [
            d
            async for d in client_c.stream_chat(
                [], BasaltRequestOptions(), cancel_event=cancel, timeout_s=1.0
            )
        ]
        self.assertEqual(deltas, [])

    async def test_check_health_and_clear_cache(self) -> None:
        base = "http://127.0.0.1:8080"
        fake = _FakeHttpSession(
            {
                f"{base}/health": _FakeResponse(json_body={"loaded": True}),
                f"{base}/v1/models": _FakeResponse(
                    json_body={"data": [{"id": "qwen4", "max_context": 32768}]}
                ),
                f"{base}/v1/cache/clear": _FakeResponse(json_body={"ok": True}),
            }
        )
        client = BasaltClient(base, "qwen4", session=cast(aiohttp.ClientSession, fake))
        self.assertEqual(await client.check_health(), 32768)
        await client.clear_cache()
        self.assertEqual(fake.requests[-1][:3], ("POST", f"{base}/v1/cache/clear", {}))

        unloaded = _FakeHttpSession({f"{base}/health": _FakeResponse(json_body={"loaded": False})})
        c2 = BasaltClient(base, "qwen4", session=cast(aiohttp.ClientSession, unloaded))
        with self.assertRaises(BasaltError):
            await c2.check_health()

    async def test_stream_chat_records_timings_and_trace_spans(self) -> None:
        url = "http://127.0.0.1:8080/v1/chat/completions"
        lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"look"}}]}\n',
            (
                b'data: {"choices":[{"delta":{"content":"\xc2\xabnoop!\xc2\xbb"},'
                b'"finish_reason":"stop"}]}\n'
            ),
            (
                b"data: "
                + json.dumps(
                    {
                        "choices": [],
                        "timings": {"prompt_ms": 120.5, "read_ms": 118.0, "cache_n": 900},
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 900},
                            "completion_tokens_details": {"reasoning_tokens": 2},
                        },
                    }
                ).encode()
                + b"\n"
            ),
            b"data: [DONE]\n",
        ]
        fake = _FakeHttpSession({url: _FakeResponse(lines=lines)})
        client = BasaltClient(session=cast(aiohttp.ClientSession, fake))
        tr = TurnTrace(turn_id="T001")
        deltas = [d async for d in client.stream_chat([], BasaltRequestOptions(), trace=tr)]
        self.assertEqual(deltas[-1].reasoning_tokens, 2)
        assert deltas[-1].timings is not None
        self.assertEqual(deltas[-1].timings["prompt_ms"], 120.5)
        span_names = {s["name"] for s in tr.spans}
        self.assertIn("req_json_pack", span_names)
        self.assertIn("srv_vis_prep", span_names)
        self.assertIn("cli_req_start", tr.marks)
        self.assertIn("cli_tok0", tr.marks)
        self.assertIn("cli_content0", tr.marks)
        self.assertIn("cli_stream_done", tr.marks)
        self.assertEqual(tr.meta["sse_chunks"], 2)

    def test_engine_log_tailer_parses_new_lines_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "engine.log"
            log.write_text("old decode expert cache hit rate: 10.0% (1 hits / 10 lookups)\n")
            tailer = BasaltEngineLogTailer(log)
            self.assertEqual(tailer.poll_turn_stats(), {})
            with log.open("a", encoding="utf-8") as fh:
                fh.write(
                    "12-27 22:37:29 basalt batch: async loan return: restored 464 slots, batch 64\n"
                    "12-27 22:37:29 basalt serve: decode expert cache hit rate: "
                    "90.4% (60435 hits / 66880 lookups)\n"
                    "12-27 22:37:29 basalt grammar: 63 windows checked, 1 masked resamples, "
                    "0 drafts pruned, 0 forced, 5.704 ms in grammar code (90.55 us/window)\n"
                )
            stats = tailer.poll_turn_stats()
            self.assertEqual(stats["expert_hit_pct"], 90.4)
            self.assertEqual(stats["grammar_ms"], 5.704)
            self.assertEqual(stats["loan_slots"], 464)
            self.assertEqual(tailer.poll_turn_stats(), {})


if __name__ == "__main__":
    unittest.main()
