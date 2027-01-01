"""CPU unit tests for the live HTML sandbox evaluation suite."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aiohttp import ClientSession

from engine.ports import SessionResult, TurnDatasetRecord, TurnMetrics
from scripts.eval_sandbox import (
    EVAL_TASKS,
    TASK_ORDER,
    SandboxServer,
    TaskTelemetry,
    evaluate_task_outcome,
    format_eval_table,
    write_eval_report,
)


def _metric(turn_id: int, changed: bool, prompt_tokens: int) -> TurnMetrics:
    return TurnMetrics(
        turn_id=turn_id,
        frame_changed=changed,
        ttft_ms=100.0,
        total_ms=200.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=20,
        cached_tokens=0,
        finish_reason="stop",
        action_text="«click!500,500»",
        error=None,
        collapsed_images=0,
    )


def _record(turn_id: int, reasoning: str) -> TurnDatasetRecord:
    return TurnDatasetRecord(
        turn_id=turn_id,
        task="eval",
        frame_changed=True,
        image_path="f.bmp",
        stamp="",
        reasoning=reasoning,
        action_text="«click!500,500»",
        executed_steps=(),
        error=None,
        finish_reason="stop",
        ttfa_ms=150.0,
    )


class EvalSandboxServerTest(unittest.IsolatedAsyncioTestCase):
    async def _assert_task_html(
        self, http: ClientSession, base: str, name: str, ids: tuple[str, ...]
    ) -> None:
        async with http.get(f"{base}/task/{name}") as resp:
            self.assertEqual(resp.status, 200)
            body = await resp.text()
            for elem_id in ids:
                self.assertIn(elem_id, body)
            if name == "sniper":
                self.assertIn("out of order", body)

    async def test_serves_all_tasks_and_next_switch(self) -> None:
        server = SandboxServer()
        base = f"http://127.0.0.1:{await server.start()}"
        expected_ids = {
            "search": ("search-input", "search-submit"),
            "sniper": ("btn-translate", "btn-neon", "btn-no-thanks", "btn-settings"),
            "hover_menu": ("hover-zone", "ctx-zone", "ctx-translate"),
        }
        try:
            async with ClientSession() as http:
                for name in TASK_ORDER:
                    await self._assert_task_html(http, base, name, expected_ids[name])
                async with http.get(f"{base}/task/unknown") as resp:
                    self.assertEqual(resp.status, 404)
                async with http.get(f"{base}/api/next?current=search") as resp:
                    self.assertEqual(await resp.json(), {"task": "search", "switch": False})
                server.store.set_active_task("sniper")
                async with http.get(f"{base}/api/next?current=search") as resp:
                    self.assertEqual(await resp.json(), {"task": "sniper", "switch": True})
        finally:
            await server.stop()

    async def test_records_events_into_state_snapshot(self) -> None:
        server = SandboxServer()
        base = f"http://127.0.0.1:{await server.start()}"
        events = [
            {
                "task": "search",
                "kind": "click",
                "hit": True,
                "dx_px": 4.0,
                "dy_px": -2.0,
                "has_focus": True,
            },
            {"task": "search", "kind": "step", "step": "focused"},
            {"task": "search", "kind": "step", "step": "submitted", "value": "path of exile 2"},
            {"task": "search", "kind": "blur"},
            {"task": "search", "kind": "complete"},
        ]
        try:
            async with ClientSession() as http:
                for ev in events:
                    async with http.post(f"{base}/api/event", json=ev) as resp:
                        self.assertEqual(resp.status, 200)
                async with http.get(f"{base}/api/state/search") as resp:
                    self.assertEqual(resp.status, 200)
                    state = await resp.json()
            self.assertTrue(state["completed"])
            self.assertEqual(state["steps"], ["focused", "submitted"])
            self.assertEqual(state["submitted_value"], "path of exile 2")
            self.assertEqual(state["focus_lost_events"], 1)
            self.assertEqual(len(state["clicks"]), 1)
        finally:
            await server.stop()

    async def test_ready_event_and_reset_keep_ready(self) -> None:
        server = SandboxServer()
        base = f"http://127.0.0.1:{await server.start()}"
        try:
            self.assertFalse(await server.store.wait_ready("sniper", timeout_s=0.05))
            async with ClientSession() as http:
                waiter = asyncio.create_task(server.store.wait_ready("sniper", timeout_s=2.0))
                await asyncio.sleep(0.02)
                ev = {"task": "sniper", "kind": "ready"}
                async with http.post(f"{base}/api/event", json=ev) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertTrue(await waiter)
                async with http.get(f"{base}/api/state/sniper") as resp:
                    self.assertTrue((await resp.json())["ready"])
            server.store.reset_task("sniper", keep_ready=True)
            self.assertTrue(server.store.snapshot("sniper").ready)
            server.store.reset_task("sniper")
            self.assertFalse(server.store.snapshot("sniper").ready)
        finally:
            await server.stop()


class EvalReportTest(unittest.TestCase):
    def test_evaluate_pass_and_fail_metrics_and_report(self) -> None:
        spec = EVAL_TASKS["search"]
        res_pass = SessionResult(
            status="done",
            text="ok",
            turns=(_metric(1, True, 5000), _metric(2, False, 2200)),
            records=(_record(1, "looks good"), _record(2, "I have thought about this long enough")),
        )
        tel_pass = TaskTelemetry(
            clicks=[
                {"hit": True, "dx_px": 2.0, "dy_px": -4.0, "has_focus": True},
                {"hit": False, "dx_px": 10.0, "dy_px": 8.0, "has_focus": False},
            ],
            steps=["focused", "submitted"],
            completed=True,
            focus_lost_events=1,
        )
        ev_pass = evaluate_task_outcome(spec, res_pass, tel_pass, 4.25)
        self.assertTrue(ev_pass.passed)
        self.assertEqual((ev_pass.clicks_hit, ev_pass.clicks_total), (1, 2))
        self.assertEqual(ev_pass.hit_rate_pct, 50.0)
        self.assertEqual((ev_pass.median_abs_dx_px, ev_pass.median_abs_dy_px), (6.0, 6.0))
        self.assertEqual(ev_pass.blind_turns, 1)
        self.assertEqual(ev_pass.think_truncations, 1)
        self.assertEqual(ev_pass.focus_lost_clicks, 1)
        self.assertEqual(ev_pass.blur_events, 1)
        self.assertEqual(ev_pass.missing_steps, ())

        tel_fail = TaskTelemetry(clicks=[], steps=["focused"], completed=False)
        ev_fail = evaluate_task_outcome(spec, res_pass, tel_fail, 2.0)
        self.assertFalse(ev_fail.passed)
        self.assertEqual(ev_fail.missing_steps, ("submitted",))

        table = format_eval_table([ev_pass, ev_fail])
        self.assertIn("PASS", table)
        self.assertIn("FAIL", table)
        self.assertIn("1/2 passed", table)

        with tempfile.TemporaryDirectory() as tmp:
            out = write_eval_report(Path(tmp), [ev_pass, ev_fail], {"cursor_park": "direct"})
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["all_passed"])
            self.assertEqual(payload["meta"]["cursor_park"], "direct")
            self.assertEqual(len(payload["results"]), 2)


if __name__ == "__main__":
    unittest.main()
