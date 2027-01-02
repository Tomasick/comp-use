"""Unit tests for Producer/Consumer streaming, chain-abort, and early bg_settle overlap."""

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
from engine.input_guard import BridgeInputGuard
from engine.pacer import ActionPacer, PacingProfile
from engine.ports import SessionHooks
from engine.session import AgentSession
from engine.turn_exec import ChunkExecEnv
from engine.turn_stream import TurnStreamDeps, stream_and_execute_turn


class _ChainDesktop:
    def __init__(self, *, ui_changes: bool = True) -> None:
        self.monitor = MonitorGeometry(name="DP-1", physical_w=1920, physical_h=1080)
        self.box = compute_letterbox(self.monitor)
        self.ui_changes = ui_changes
        self.executed: list[RilStep] = []
        self.probes = self.captures = self.released = 0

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
        del force, encode_cached, focus, focus_radius
        if probe_only:
            self.probes += 1
            pct = 0.2 if self.ui_changes else 0.0
            return CapturedFrame(
                None,
                self.ui_changes,
                1.0,
                (500, 500),
                self.monitor,
                self.box,
                roi_changed=self.ui_changes,
                changed_pct=pct,
            )
        self.captures += 1
        return CapturedFrame(
            f"frame_{self.captures}.bmp",
            True,
            2.0,
            (500, 500),
            self.monitor,
            self.box,
            image_tokens=1296,
        )

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        del typing_delay_ms
        self.executed.append(step)
        return ExecResult()

    def release_all(self) -> None:
        self.released += 1


class _DelayedInference:
    def __init__(
        self, deltas: list[BasaltDelta], *, release_tail: asyncio.Event | None = None
    ) -> None:
        self.session_id = "s1"
        self._deltas = deltas
        self._release_tail = release_tail
        self.drained: list[bool] = []
        self.tail_started = asyncio.Event()

    def new_session(self) -> str:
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
        del messages, options, trace, timeout_s
        completed = True
        for idx, d in enumerate(self._deltas):
            if cancel_event is not None and cancel_event.is_set():
                completed = False
                break
            if idx == len(self._deltas) - 1 and self._release_tail is not None:
                self.tail_started.set()
                await self._release_tail.wait()
            yield d
        self.drained.append(completed)


class _TwoTurnInf:
    def __init__(self, scripts: list[list[BasaltDelta]]) -> None:
        self.session_id = "s"
        self.calls: list[list[dict[str, Any]]] = []
        self.scripts = list(scripts)

    def new_session(self) -> str:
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
        del options, cancel_event, trace, timeout_s
        self.calls.append(messages)
        for item in self.scripts.pop(0):
            yield item


def _make_deps(inf: Any, desk: _ChainDesktop, cfg: HarnessConfig) -> TurnStreamDeps:
    now = 0.0

    def clock() -> float:
        nonlocal now
        now += 15.0
        return now

    pacer = ActionPacer(PacingProfile.from_config(cfg), clock_ms=clock)
    env = ChunkExecEnv(
        desk, BridgeInputGuard(desk), pacer, asyncio.Event(), desk.box, (500, 500), True, clock, cfg
    )
    return TurnStreamDeps(inf, env, SessionHooks(), 1, (500, 500))


class TurnStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_producer_consumer_executes_step1_before_sse_tail_and_drains(self) -> None:
        release_tail, d = asyncio.Event(), BasaltDelta
        inf = _DelayedInference(
            [
                d(text="«key!super,space>"),
                d(text='type!"telegram">'),
                d(text="key!return»"),
                d(
                    text="",
                    finished=True,
                    finish_reason="stop",
                    prompt_tokens=100,
                    cached_tokens=90,
                ),
            ],
            release_tail=release_tail,
        )
        desk = _ChainDesktop(ui_changes=True)
        cfg = HarnessConfig(
            settle_ms=10, chain_opener_gate_ms=40, chain_step_gap_ms=0, single_event=False
        )
        deps = _make_deps(inf, desk, cfg)
        opts = BasaltRequestOptions(max_tokens=128, temperature=0.1)
        task = asyncio.create_task(stream_and_execute_turn(deps, [], opts, 0.0, TurnTrace("T1")))
        await asyncio.wait_for(inf.tail_started.wait(), timeout=1.0)
        await asyncio.sleep(0.08)
        self.assertGreaterEqual(len(desk.executed), 1)
        release_tail.set()
        res = await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(inf.drained, [True])
        self.assertEqual(
            desk.executed,
            [
                RilEvent("key", ("super", "space")),
                RilText("telegram"),
                RilEvent("key", ("return",)),
            ],
        )
        assert res.bg_settle is not None
        await res.bg_settle

    async def test_chain_abort_skips_tail_steps_and_still_drains_sse(self) -> None:
        d = BasaltDelta
        inf = _DelayedInference(
            [
                d(text='«key!super,space>type!"telegram">key!return»'),
                d(text="", finished=True, finish_reason="stop"),
            ]
        )
        desk = _ChainDesktop(ui_changes=False)
        cfg = HarnessConfig(settle_ms=10, chain_opener_gate_ms=30, min_frame_diff_pct=0.03)
        deps = _make_deps(inf, desk, cfg)
        opts = BasaltRequestOptions(max_tokens=128, temperature=0.1)
        res = await stream_and_execute_turn(deps, [], opts, 0.0, TurnTrace("T1"))
        self.assertEqual(desk.executed, [RilEvent("key", ("super", "space"))])
        self.assertTrue(res.state.chain_aborted)
        self.assertIn("chain aborted after step 1", res.state.error or "")
        self.assertEqual(inf.drained, [True])
        self.assertIsNone(res.bg_settle)

    async def test_session_reports_chain_abort_error_on_next_turn(self) -> None:
        d = BasaltDelta
        scripts = [
            [d(text='«key!super,space>type!"tg">key!return»', finished=True, finish_reason="stop")],
            [d(text='«done!"ok"»', finished=True, finish_reason="stop")],
        ]
        desk, inf = _ChainDesktop(ui_changes=False), _TwoTurnInf(scripts)
        now = 0.0

        def clock() -> float:
            nonlocal now
            now += 20.0
            return now

        cfg = HarnessConfig(settle_ms=10, chain_opener_gate_ms=25, min_frame_diff_pct=0.03)
        res = await AgentSession(desk, inf, config=cfg, clock_ms=clock).run_task("open tg")
        self.assertEqual(res.status, "done")
        self.assertEqual(
            desk.executed, [RilEvent("key", ("super", "space")), RilEvent("done", ("ok",))]
        )
        self.assertIn("chain aborted after step 1", str(inf.calls[1][-1]["content"]))

    async def test_interrupt_mid_chain_skips_remaining_steps(self) -> None:
        d = BasaltDelta
        inf = _DelayedInference(
            [
                d(text='«key!super,space>type!"telegram">key!return»'),
                d(text="", finished=True, finish_reason="stop"),
            ]
        )
        desk = _ChainDesktop(ui_changes=True)
        cfg = HarnessConfig(settle_ms=10, chain_opener_gate_ms=30)
        deps = _make_deps(inf, desk, cfg)
        orig_exec = desk.execute

        def _exec_and_cancel(step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
            res = orig_exec(step, typing_delay_ms=typing_delay_ms)
            deps.env.cancel_event.set()
            return res

        desk.execute = _exec_and_cancel  # type: ignore[method-assign]
        opts = BasaltRequestOptions(max_tokens=128, temperature=0.1)
        res = await stream_and_execute_turn(deps, [], opts, 0.0, TurnTrace("T1"))
        self.assertEqual(desk.executed, [RilEvent("key", ("super", "space"))])
        self.assertIsNone(res.bg_settle)

    async def test_terminal_done_starts_no_bg_settle(self) -> None:
        d = BasaltDelta
        inf = _DelayedInference([d(text='«done!"готово"»', finished=True, finish_reason="stop")])
        desk = _ChainDesktop(ui_changes=True)
        deps = _make_deps(inf, desk, HarnessConfig(settle_ms=10))
        opts = BasaltRequestOptions(max_tokens=128, temperature=0.1)
        res = await stream_and_execute_turn(deps, [], opts, 0.0, TurnTrace("T1"))
        self.assertEqual(desk.executed, [RilEvent("done", ("готово",))])
        self.assertIsNone(res.bg_settle)


if __name__ == "__main__":
    unittest.main()
