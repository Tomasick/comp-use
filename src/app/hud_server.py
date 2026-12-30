"""Loopback-only `aiohttp` WebSocket server broadcasting HUD events non-blockingly."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any

from aiohttp import WSMsgType, web

from app.hud_store import HudStateStore
from core.hud_protocol import HudEvent

CLIENT_QUEUE_MAX = 64


def _enqueue_nonblocking(queue: asyncio.Queue[dict[str, Any] | None], msg: dict[str, Any]) -> None:
    if not queue.full():
        queue.put_nowait(msg)
        return
    kept: list[dict[str, Any] | None] = []
    dropped_level = False
    while not queue.empty():
        item = queue.get_nowait()
        if not dropped_level and item is not None and item.get("type") == "voice_level":
            dropped_level = True
            continue
        kept.append(item)
    if not dropped_level and kept:
        kept.pop(0)
    for item in kept:
        queue.put_nowait(item)
    if not queue.full():
        queue.put_nowait(msg)


class HudServer:
    """Loopback-only `aiohttp` WebSocket server broadcasting HUD events without blocking callers."""

    def __init__(self, store: HudStateStore, *, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.store = store
        self.host = host
        self.port = port
        self._clients: dict[web.WebSocketResponse, asyncio.Queue[dict[str, Any] | None]] = {}
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    async def start(self) -> int:
        """Bind the HTTP/WS server and return the actual listening port."""
        app = web.Application()
        app.router.add_get("/ws", self._handle_ws)
        app.router.add_get("/health", self._handle_health)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        sockets = getattr(getattr(self._site, "_server", None), "sockets", None) or ()
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        """Close all active WebSocket clients and shut down the `aiohttp` runner."""
        for ws, queue in list(self._clients.items()):
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(None)
            with contextlib.suppress(Exception):
                await ws.close()
        self._clients.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    def publish(self, event: HudEvent) -> None:
        """Update state and fan out serialized events to every connected client non-blockingly."""
        payloads = self.store.apply(event)
        if not payloads or not self._clients:
            return
        for queue in list(self._clients.values()):
            for msg in payloads:
                _enqueue_nonblocking(queue, msg)

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "clients": len(self._clients)})

    async def _sender_loop(
        self, ws: web.WebSocketResponse, queue: asyncio.Queue[dict[str, Any] | None]
    ) -> None:
        while not ws.closed:
            msg = await queue.get()
            if msg is None:
                return
            await ws.send_str(json.dumps(msg, ensure_ascii=False))

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=CLIENT_QUEUE_MAX)
        queue.put_nowait(self.store.snapshot())
        self._clients[ws] = queue
        sender = asyncio.create_task(self._sender_loop(ws, queue))
        try:
            async for raw in ws:
                if raw.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        finally:
            self._clients.pop(ws, None)
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender
        return ws
