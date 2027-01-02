"""Direct async HTTP/1.1 keep-alive + SSE client for local Basalt inference."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import aiohttp

from adapters.basalt_log import mark_http_sent, note_delta_arrival, record_chunk_stats
from adapters.basalt_proto import (
    BasaltDelta,
    BasaltError,
    BasaltRequestOptions,
    PreencodedMedia,
    build_chat_payload,
    event_to_delta,
    opt_int,
    parse_preencode_response,
    parse_sse_line,
)
from core.trace import TurnTrace, mono_ns

DEFAULT_CONTEXT_TOKENS = 32768


def _new_session_id() -> str:
    return f"cua-{uuid.uuid4().hex[:12]}"


class BasaltClient:
    """Persistent HTTP keep-alive client pinned to a single Basalt conversation slot."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "qwen4",
        *,
        api_key: str = "",
        session_id: str | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.session_id = session_id or _new_session_id()
        self._http = session
        self._owns_http = session is None
        self._think_close_token_id: int | None = None

    @property
    def think_close_token_id(self) -> int | None:
        """Cached Basalt vocabulary ID for `</think>`, or `None` if unavailable."""
        return self._think_close_token_id

    async def __aenter__(self) -> BasaltClient:
        if self._http is None:
            connector = aiohttp.TCPConnector(keepalive_timeout=60, limit=4)
            self._http = aiohttp.ClientSession(connector=connector)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._owns_http and self._http is not None:
            await self._http.close()
            self._http = None

    def new_session(self) -> str:
        """Rotate `session_id` to start a fresh Basalt KV-cache conversation."""
        self.session_id = _new_session_id()
        return self.session_id

    def session_headers(self, session_id: str | None = None) -> dict[str, str]:
        """Return HTTP headers enabling Basalt slot pinning and session affinity."""
        headers = {
            "x-session-conversations": "1",
            "x-session-id": session_id or self.session_id,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _require_http(self) -> aiohttp.ClientSession:
        if self._http is None:
            raise BasaltError("BasaltClient is not open; use `async with BasaltClient(...)`")
        return self._http

    async def _raise_bad_status(self, response: aiohttp.ClientResponse) -> None:
        if response.status != 200:
            body = await response.text()
            raise BasaltError(
                f"Basalt answered {response.status}: {body[:400]}",
                status=response.status,
            )

    async def check_health(self) -> int:
        """Verify `/health` is loaded and `/v1/models` exposes `self.model`; return context size."""
        http = self._require_http()
        try:
            async with http.get(f"{self.base_url}/health", headers=self.session_headers()) as resp:
                await self._raise_bad_status(resp)
                health = await resp.json()
            if health.get("loaded") is False:
                raise BasaltError(f"Basalt model is not loaded yet ({health})")
            async with http.get(
                f"{self.base_url}/v1/models", headers=self.session_headers()
            ) as resp:
                await self._raise_bad_status(resp)
                payload = await resp.json()
        except aiohttp.ClientError as exc:
            raise BasaltError(f"cannot reach Basalt at {self.base_url}: {exc}") from exc

        models = {m["id"]: m for m in payload.get("data", []) if isinstance(m, dict) and "id" in m}
        if self.model not in models:
            available = ", ".join(sorted(models)) or "(none)"
            raise BasaltError(f"Basalt does not serve model {self.model!r}. Available: {available}")
        await self.resolve_think_close_token()
        info = models[self.model]
        for key in ("max_model_len", "context_length", "max_context"):
            if (ctx := opt_int(info.get(key))) is not None and ctx > 0:
                return ctx
        return DEFAULT_CONTEXT_TOKENS

    async def resolve_think_close_token(self) -> int | None:
        """Discover and cache the single token ID for `</think>` via Basalt `POST /tokenize`."""
        if self._think_close_token_id is not None:
            return self._think_close_token_id
        http = self._require_http()
        try:
            async with http.post(
                f"{self.base_url}/tokenize",
                json={"content": "</think>", "parse_special": True},
                headers=self.session_headers(),
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
        except (aiohttp.ClientError, ValueError, OSError):
            return None
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if isinstance(tokens, list) and len(tokens) == 1 and opt_int(tokens[0]) is not None:
            self._think_close_token_id = int(tokens[0])
            return self._think_close_token_id
        return None

    async def preencode_image(
        self,
        image_path: str,
        *,
        cancel_event: asyncio.Event | None = None,
        timeout_s: float = 10.0,
    ) -> PreencodedMedia | None:
        """Eager `POST /v1/vision/encode` call to warm patched Basalt's `MediaCache`."""
        if not image_path:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        http = self._require_http()
        try:
            async with http.post(
                f"{self.base_url}/v1/vision/encode",
                json={"model": self.model, "url": image_path},
                headers=self.session_headers(),
                timeout=aiohttp.ClientTimeout(total=timeout_s),
            ) as resp:
                if resp.status in (404, 405, 501):
                    raise BasaltError(
                        f"Basalt answered {resp.status} for POST /v1/vision/encode — "
                        "comp-use requires patched Basalt "
                        "(apply basalt/patches/ — see basalt/PATCHES.md)",
                        status=resp.status,
                    )
                if resp.status != 200:
                    return None
                return parse_preencode_response(await resp.json())
        except (aiohttp.ClientError, TimeoutError, ValueError, OSError):
            return None

    async def clear_cache(self) -> None:
        """Ask Basalt to drop cached KV/conversation state."""
        http = self._require_http()
        async with http.post(
            f"{self.base_url}/v1/cache/clear",
            json={},
            headers=self.session_headers(),
        ) as resp:
            await self._raise_bad_status(resp)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: TurnTrace | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        """Stream `/v1/chat/completions` deltas, draining cleanly to `[DONE]` unless cancelled."""
        if cancel_event is not None and cancel_event.is_set():
            return
        if timeout_s is not None and timeout_s <= 0:
            raise TimeoutError("Basalt request timed out")
        http = self._require_http()
        effective_sid = options.session_id or self.session_id
        body = self._pack_request(messages, options, trace, session_id=effective_sid)
        headers = {**self.session_headers(effective_sid), "Content-Type": "application/json"}
        deadline = asyncio.get_running_loop().time() + timeout_s if timeout_s is not None else None
        post_kwargs: dict[str, Any] = {"data": body, "headers": headers}
        if timeout_s is not None:
            post_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout_s)
        t_write = mono_ns()
        req_ctx = http.post(f"{self.base_url}/v1/chat/completions", **post_kwargs)
        response = await _await_or_cancel(req_ctx.__aenter__(), cancel_event, deadline)
        if response is _CANCELLED:
            return
        try:
            mark_http_sent(trace, t_write, response)
            await self._raise_bad_status(response)
            saw_finish, gaps_ms = False, []
            prev_ns: int | None = None
            async for delta in _iter_sse_deltas(response.content, cancel_event, deadline):
                if trace is not None and (delta.text or delta.reasoning):
                    prev_ns = note_delta_arrival(trace, bool(delta.text), prev_ns, gaps_ms)
                saw_finish = saw_finish or delta.finished
                yield delta
            if trace is not None:
                record_chunk_stats(trace, gaps_ms)
            if not saw_finish and not (cancel_event is not None and cancel_event.is_set()):
                yield BasaltDelta(finished=True, finish_reason="stop")
        finally:
            await req_ctx.__aexit__(None, None, None)

    def _pack_request(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        trace: TurnTrace | None,
        *,
        session_id: str | None = None,
    ) -> bytes:
        payload = build_chat_payload(self.model, session_id or self.session_id, messages, options)
        t_pack = mono_ns()
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if trace is not None:
            trace.add_span(
                "req_json_pack", t_pack, mono_ns() - t_pack, meta={"payload_bytes": len(body)}
            )
        return body


_CANCELLED = object()


async def _await_or_cancel(
    coro: Any, cancel_event: asyncio.Event | None, deadline: float | None
) -> Any:
    """Await `coro`, cancelling immediately on `cancel_event` or raising `TimeoutError`."""
    if cancel_event is not None and cancel_event.is_set():
        coro.close()
        return _CANCELLED
    remaining = deadline - asyncio.get_running_loop().time() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        coro.close()
        raise TimeoutError("Basalt request timed out")
    if cancel_event is None and remaining is None:
        return await coro
    task = asyncio.create_task(coro)
    waiter = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    tasks = {task, waiter} if waiter is not None else {task}
    try:
        done, pending = await asyncio.wait(
            tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
        )
        for p in pending:
            p.cancel()
        if task in done:
            return task.result()
        task.cancel()
        if waiter is not None and waiter in done:
            return _CANCELLED
        raise TimeoutError("Basalt request timed out")
    except BaseException:
        task.cancel()
        if waiter is not None:
            waiter.cancel()
        raise


async def _iter_sse_deltas(
    content: Any, cancel_event: asyncio.Event | None, deadline: float | None = None
) -> AsyncIterator[BasaltDelta]:
    it = content.__aiter__()
    while True:
        try:
            raw_line = await _await_or_cancel(it.__anext__(), cancel_event, deadline)
        except StopAsyncIteration:
            return
        if raw_line is _CANCELLED:
            return
        event = parse_sse_line(raw_line)
        if event == "done":
            return
        if event is None:
            continue
        delta = event_to_delta(event)
        if delta is not None:
            yield delta
