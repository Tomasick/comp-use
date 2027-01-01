"""Unit tests for `AgentSession` orchestration, streaming RIL execution, and abort."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame, ExecResult
from core.coords import compute_letterbox
from core.trace import TurnTrace
from core.types import HarnessConfig, LetterboxSpec, MonitorGeometry, RilEvent, RilStep, RilText
from engine.ports import SessionHooks
from engine.session import AgentSession


class FakeDesktop:
    def __init__(self) -> None:
        self.monitor = MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080, y=180)
        self.box = compute_letterbox(self.monitor)
        self.executed: list[RilStep] = []
        self.released = 0
        self.capture_count = 0

    def refresh_monitors(self) -> tuple[MonitorGeometry, LetterboxSpec]:
        return self.monitor, self.box

    def capture(
        self,
        *,
        force: bool = False,
        probe_only: bool = False,
        encode_cached: bool = False,
        focus: tuple[int, int] | None = None,
        focus_radius: int = 16,
    ) -> CapturedFrame:
        del force, probe_only, encode_cached, focus, focus_radius
        self.capture_count += 1
        p = f"frame_{self.capture_count}.bmp"
        return CapturedFrame(p, True, 4.0, (640, 360), self.monitor, self.box, image_tokens=880)

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        del typing_delay_ms
        self.executed.append(step)
        return ExecResult()

    def release_all(self) -> None:
        self.released += 1


class ScriptedInference:
    def __init__(self, scripts: list[list[BasaltDelta]]) -> None:
        self.session_id = "sess-init"
        self.scripts = list(scripts)
        self.calls: list[list[dict[str, Any]]] = []
        self.options: list[BasaltRequestOptions] = []
        self.drained: list[bool] = []
        self.on_first_chunk: Any = None
        self.rotated = 0

    def new_session(self) -> str:
        self.rotated += 1
        self.session_id = f"sess-{self.rotated}"
        return self.session_id

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: TurnTrace | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        del trace, timeout_s
        self.calls.append(messages)
        self.options.append(options)
        deltas = self.scripts.pop(0)
        completed = True
        for idx, delta in enumerate(deltas):
            if cancel_event is not None and cancel_event.is_set():
                completed = False
                break
            yield delta
            if idx == 0 and self.on_first_chunk is not None:
                self.on_first_chunk()
                self.on_first_chunk = None
        self.drained.append(completed)


class AgentSessionTest(unittest.IsolatedAsyncioTestCase):
    async def test_streams_ril_and_drains_sse_cleanly(self) -> None:
        d = BasaltDelta
        scripts = [
            [
                d(text="«click!100,200"),
                d(
                    text="»",
                    finished=True,
                    finish_reason="stop",
                    prompt_tokens=1000,
                    cached_tokens=0,
                ),
            ],
            [
                d(text='«type!"При'),
                d(text='вет"'),
                d(
                    text="»",
                    finished=True,
                    finish_reason="stop",
                    prompt_tokens=1950,
                    cached_tokens=1005,
                ),
            ],
            [d(text='«done!"готово"»', finished=True, finish_reason="stop", cached_tokens=1956)],
        ]
        desktop, inference = FakeDesktop(), ScriptedInference(scripts)
        result = await AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0)).run_task(
            "Поприветствуй"
        )
        self.assertEqual((result.status, result.text, len(result.turns)), ("done", "готово", 3))
        self.assertEqual(inference.drained, [True, True, True])
        self.assertEqual(result.turns[1].cached_tokens, 1005)
        self.assertEqual(
            desktop.executed,
            [
                RilEvent("click", ("100", "200")),
                RilText("Привет"),
                RilEvent("done", ("готово",)),
            ],
        )

    async def test_invalid_action_reports_error_on_next_turn(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [BasaltDelta(text="«click!bad,10»", finished=True, finish_reason="stop")],
                [BasaltDelta(text='«done!"recovered"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        result = await session.run_task("Test validation")

        self.assertEqual(result.status, "done")
        self.assertEqual(desktop.executed, [RilEvent("done", ("recovered",))])
        second_user = inference.calls[1][-1]["content"]
        self.assertIn("Error in your last action:", str(second_user))

    async def test_interrupt_stops_stream_and_releases_inputs(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [
                    BasaltDelta(text="«click!10,20"),
                    BasaltDelta(text="»", finished=True, finish_reason="stop"),
                ]
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_first_chunk = lambda: session.interrupt("double_esc")

        result = await session.run_task("Abort me")
        self.assertEqual(result.status, "interrupted")
        self.assertEqual(result.text, "double_esc")
        self.assertEqual(desktop.released, 1)
        self.assertEqual(inference.drained, [False])

    async def test_session_persists_across_tasks_until_reset(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [BasaltDelta(text='«done!"first"»', finished=True, finish_reason="stop")],
                [BasaltDelta(text='«done!"second"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        await session.run_task("Task 1")
        sid1 = inference.session_id
        await session.run_task("Task 2")
        self.assertEqual(inference.session_id, sid1)
        self.assertEqual(len(session.history.turns), 2)

        session.reset()
        self.assertNotEqual(inference.session_id, sid1)
        self.assertEqual(session.history.turns, [])

    async def test_out_of_bounds_coords_rejected_and_reported(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [BasaltDelta(text="«click!1200,500»", finished=True, finish_reason="stop")],
                [BasaltDelta(text="«click!100,600»", finished=True, finish_reason="stop")],
                [BasaltDelta(text='«done!"ok"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        result = await session.run_task("Open channel")
        self.assertEqual(result.status, "done")
        self.assertEqual(
            desktop.executed,
            [RilEvent("click", ("100", "600")), RilEvent("done", ("ok",))],
        )
        assert result.turns[0].error is not None
        self.assertIn("out of screen bounds", result.turns[0].error)
        second_user = inference.calls[1][-1]["content"]
        self.assertIn("Error in your last action:", str(second_user))
        self.assertIn("out of screen bounds", str(second_user))

    async def test_effort_and_temperature_propagate_to_basalt_options(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [[BasaltDelta(text='«done!"ok"»', finished=True, finish_reason="stop")]]
        )
        cfg = HarnessConfig(effort="low", temperature=0.3, reasoning_budget_tokens=96, settle_ms=0)
        await AgentSession(desktop, inference, config=cfg).run_task("Check options")
        opts = inference.options[0]
        self.assertEqual(
            (opts.effort, opts.temperature, opts.max_tokens, opts.reasoning_budget_tokens),
            ("low", 0.3, 1024, 96),
        )

    async def test_session_emits_traces_dataset_records_and_hooks(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [
                    BasaltDelta(
                        reasoning="click the button",
                        text='«done!"ok"»',
                        finished=True,
                        finish_reason="stop",
                        prompt_tokens=1500,
                        cached_tokens=500,
                        completion_tokens=10,
                        reasoning_tokens=3,
                    )
                ]
            ]
        )
        frames_seen: list[tuple[int, str]] = []
        traces_seen: list[str] = []
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        session.set_hooks(
            SessionHooks(
                on_frame=lambda tid, path: frames_seen.append((tid, path)),
                on_turn_trace=lambda _tr, line: traces_seen.append(line),
            )
        )
        result = await session.run_task("Check hooks")
        self.assertEqual(len(result.traces), 1)
        self.assertEqual(len(result.records), 1)
        self.assertEqual(frames_seen, [(1, "frame_1.bmp")])
        self.assertEqual(len(traces_seen), 1)
        meta = result.traces[0]["meta"]
        self.assertIn("prefix_hash", meta)
        self.assertEqual(meta["n_vis_tokens"], 880)
        self.assertEqual(meta["n_txt_tokens"], 120)
        self.assertEqual(result.records[0].reasoning, "click the button")

    async def test_right_and_repeated_clicks_stay_on_full_frame(self) -> None:
        d = BasaltDelta
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [d(text="«right!687,488»", finished=True, finish_reason="stop")],
                [d(text="«click!687,488»", finished=True, finish_reason="stop")],
                [d(text="«click!680,490»", finished=True, finish_reason="stop")],
                [d(text='«done!"ok"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        res = await session.run_task("Open menu and click")
        self.assertEqual(res.status, "done")
        self.assertIn("The pointer is at 640,360 (0..1000).", res.records[0].stamp)
        self.assertTrue(all("ZOOMED VIEW" not in rec.stamp for rec in res.records))

    async def test_inject_speech_folds_into_active_turn_and_done_preserves_queue(self) -> None:
        d = BasaltDelta
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [d(text="«click!100,200»", finished=True, finish_reason="stop")],
                [
                    d(text='«done!"searched"'),
                    d(text="»", finished=True, finish_reason="stop"),
                ],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_first_chunk = lambda: session.inject_speech("в поиске вбей новости")
        orig_stream = inference.stream_chat

        async def _wrapped_stream(*args: Any, **kwargs: Any) -> AsyncIterator[BasaltDelta]:
            if len(inference.calls) == 1:
                inference.on_first_chunk = lambda: session.inject_speech("закрой попап")
            async for delta in orig_stream(*args, **kwargs):
                yield delta

        inference.stream_chat = _wrapped_stream  # type: ignore[method-assign]  # wrap stub for 2nd turn
        res = await session.run_task("Перейди на YouTube")
        self.assertEqual((res.status, res.text, len(res.turns)), ("done", "searched", 2))
        last_user = inference.calls[1][-1]["content"]
        self.assertTrue(any("в поиске вбей новости" in str(p) for p in last_user))
        self.assertEqual(session.drain_queued_speech(), "закрой попап")


if __name__ == "__main__":
    unittest.main()
