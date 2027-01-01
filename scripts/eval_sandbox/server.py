"""Async loopback `aiohttp` server and telemetry store for the live eval sandbox."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

from scripts.eval_sandbox.pages import EVAL_TASKS, TASK_ORDER, render_task_page

MAX_EVENT_BYTES = 64 * 1024


@dataclass
class TaskTelemetry:
    """Recorded browser events for one sandbox evaluation task."""

    clicks: list[dict[str, Any]] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    completed: bool = False
    ready: bool = False
    focus_lost_events: int = 0
    submitted_value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "clicks": list(self.clicks),
            "steps": list(self.steps),
            "completed": self.completed,
            "ready": self.ready,
            "focus_lost_events": self.focus_lost_events,
            "submitted_value": self.submitted_value,
        }


class SandboxStore:
    """In-memory telemetry store shared between browser callbacks and the eval runner."""

    def __init__(self, initial_task: str = TASK_ORDER[0]) -> None:
        self.active_task = initial_task
        self._data: dict[str, TaskTelemetry] = {name: TaskTelemetry() for name in EVAL_TASKS}
        self._ready_events: dict[str, asyncio.Event] = {
            name: asyncio.Event() for name in EVAL_TASKS
        }

    def reset_task(self, name: str, *, keep_ready: bool = False) -> None:
        was_ready = keep_ready and self._data[name].ready
        self._data[name] = TaskTelemetry(ready=was_ready)
        if not was_ready:
            self._ready_events[name].clear()

    async def wait_ready(self, name: str, timeout_s: float = 5.0) -> bool:
        if self._data[name].ready:
            return True
        try:
            await asyncio.wait_for(self._ready_events[name].wait(), timeout=timeout_s)
        except TimeoutError:
            return False
        return True

    def set_active_task(self, name: str) -> None:
        if name not in EVAL_TASKS:
            raise KeyError(f"unknown eval task: {name!r}")
        self.active_task = name

    def record_event(self, payload: dict[str, Any]) -> bool:
        task_name = str(payload.get("task", ""))
        if task_name not in self._data:
            return False
        tel = self._data[task_name]
        kind = str(payload.get("kind", ""))
        if kind == "click":
            tel.clicks.append(
                {
                    "hit": bool(payload.get("hit", False)),
                    "dx_px": payload.get("dx_px"),
                    "dy_px": payload.get("dy_px"),
                    "dx_norm": payload.get("dx_norm"),
                    "dy_norm": payload.get("dy_norm"),
                    "target_id": payload.get("target_id"),
                    "has_focus": payload.get("has_focus"),
                    "button": payload.get("button"),
                }
            )
            return True
        if kind == "step":
            step = str(payload.get("step", "")).strip()
            if step and step not in tel.steps:
                tel.steps.append(step)
            if "value" in payload and payload["value"] is not None:
                tel.submitted_value = str(payload["value"])
            return True
        if kind == "ready":
            tel.ready = True
            self._ready_events[task_name].set()
        elif kind == "complete":
            tel.completed = True
        elif kind == "blur":
            tel.focus_lost_events += 1
        else:
            return False
        return True

    def snapshot(self, name: str) -> TaskTelemetry:
        tel = self._data.get(name)
        if tel is None:
            return TaskTelemetry()
        return TaskTelemetry(
            clicks=list(tel.clicks),
            steps=list(tel.steps),
            completed=tel.completed,
            ready=tel.ready,
            focus_lost_events=tel.focus_lost_events,
            submitted_value=tel.submitted_value,
        )


class SandboxServer:
    """Loopback-only `aiohttp` server hosting the interactive eval sandbox pages."""

    def __init__(
        self,
        store: SandboxStore | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.store = store or SandboxStore()
        self.host = host
        self.port = port
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> int:
        """Bind the HTTP server and return the actual listening port."""
        app = web.Application(client_max_size=MAX_EVENT_BYTES)
        app.router.add_get("/", self._handle_root)
        app.router.add_get("/task/{name}", self._handle_task)
        app.router.add_get("/api/next", self._handle_next)
        app.router.add_get("/api/state/{name}", self._handle_state)
        app.router.add_post("/api/event", self._handle_event)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        sockets = getattr(getattr(self._site, "_server", None), "sockets", None) or ()
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        """Shut down the `aiohttp` runner cleanly."""
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _handle_root(self, _request: web.Request) -> web.StreamResponse:
        raise web.HTTPFound(location=f"/task/{self.store.active_task}")

    async def _handle_task(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        if name not in EVAL_TASKS:
            return web.Response(status=404, text=f"unknown task: {name}")
        return web.Response(text=render_task_page(name), content_type="text/html")

    async def _handle_next(self, request: web.Request) -> web.Response:
        current = request.query.get("current", "")
        active = self.store.active_task
        return web.json_response({"task": active, "switch": active != current})

    async def _handle_state(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        if name not in EVAL_TASKS:
            return web.json_response({"error": "unknown task"}, status=404)
        return web.json_response(self.store.snapshot(name).to_dict())

    async def _handle_event(self, request: web.Request) -> web.Response:
        raw = await request.read()
        if len(raw) > MAX_EVENT_BYTES:
            return web.json_response({"ok": False, "error": "payload too large"}, status=413)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return web.json_response({"ok": False, "error": "invalid json"}, status=400)
        if not isinstance(payload, dict) or not self.store.record_event(payload):
            return web.json_response({"ok": False, "error": "invalid event"}, status=400)
        return web.json_response({"ok": True})
