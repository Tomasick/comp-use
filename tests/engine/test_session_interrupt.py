"""Unit tests for empty/partial interrupted turns in `AgentSession`."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from core.trace import TurnTrace
from core.types import HarnessConfig, RilText
from engine.ports import SessionHooks
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop


class _InterruptingInference:
    def __init__(self, script: list[BasaltDelta], *, cancel_before_first: bool = False) -> None:
        self.session_id = "sess-int"
        self._script = script
        self._cancel_before_first = cancel_before_first
        self.on_cancel: Any = None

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
        if self._cancel_before_first and self.on_cancel is not None:
            self.on_cancel()
            self.on_cancel = None
        for delta in self._script:
            if cancel_event is not None and cancel_event.is_set():
                return
            yield delta
            if not self._cancel_before_first and self.on_cancel is not None:
                self.on_cancel()
                self.on_cancel = None


class _StalledInference:
    def __init__(self, delay_s: float) -> None:
        self.session_id = "sess-stall"
        self._delay_s = delay_s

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
        del messages, options, cancel_event, trace, timeout_s
        await asyncio.sleep(self._delay_s)
        yield BasaltDelta(text="«noop!»", finished=True, finish_reason="stop")


class SessionInterruptTest(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_aborts_in_flight_turn_promptly(self) -> None:
        import time

        desktop = FakeDesktop()
        session = AgentSession(desktop, _StalledInference(0.5), config=HarnessConfig(settle_ms=0))
        t0 = time.monotonic()
        res = await session.run_task("slow", timeout_s=0.05)
        elapsed = time.monotonic() - t0
        self.assertEqual(res.status, "timeout")
        self.assertLess(elapsed, 0.25)

    async def test_executed_interrupted_turn_stays_synced_in_history_and_result(self) -> None:
        desktop = FakeDesktop()
        inference = _InterruptingInference(
            [BasaltDelta(text="«click!10,20»", finished=True, finish_reason="stop")]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_cancel = lambda: session.interrupt("double_esc")

        res = await session.run_task("click then abort")
        self.assertEqual(res.status, "interrupted")
        self.assertEqual(len(session.history.turns), 1)
        self.assertEqual(len(res.turns), 1)
        self.assertEqual(len(res.traces), 1)
        self.assertEqual(len(res.records), 1)
        self.assertEqual(session.history.turns[0].task_id, 1)

    async def test_prefill_cancelled_empty_turn_is_not_recorded(self) -> None:
        desktop = FakeDesktop()
        inference = _InterruptingInference(
            [BasaltDelta(text="«click!10,20»", finished=True, finish_reason="stop")],
            cancel_before_first=True,
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_cancel = lambda: session.interrupt("voice correction: нет")

        res = await session.run_task("Примите.")
        self.assertEqual(res.status, "interrupted")
        self.assertEqual(res.turns, ())
        self.assertEqual(res.traces, ())
        self.assertEqual(res.records, ())
        self.assertEqual(session.history.turns, [])
        self.assertEqual(session._turn_counter, 0)

    async def test_mid_stream_partial_without_executed_steps_skips_history(self) -> None:
        desktop = FakeDesktop()
        inference = _InterruptingInference(
            [
                BasaltDelta(text="«click!10,20"),
                BasaltDelta(text="»", finished=True, finish_reason="stop"),
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        inference.on_cancel = lambda: session.interrupt("double_esc")

        res = await session.run_task("Abort partial")
        self.assertEqual(res.status, "interrupted")
        self.assertEqual(session.history.turns, [])
        self.assertEqual(desktop.executed, [])

    async def test_interrupt_ignores_release_all_errors(self) -> None:
        for exc in (BrokenPipeError(32, "Broken pipe"), RuntimeError("bridge disconnected")):
            desktop = FakeDesktop()

            def _boom(err: Exception = exc) -> None:
                raise err

            desktop.release_all = _boom  # type: ignore[method-assign] - test double override
            session = AgentSession(
                desktop, _InterruptingInference([]), config=HarnessConfig(settle_ms=0)
            )
            events: list[Any] = []
            session.set_hooks(SessionHooks(on_hud_event=events.append))

            session.interrupt("shutdown")

            self.assertTrue(session._cancel_event.is_set())
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].status, "interrupted")
            self.assertEqual(events[0].text, "shutdown")

    async def test_session_strips_leaked_ril_tail_from_typed_execution_and_history(self) -> None:
        class _ScriptedInference:
            def __init__(self, replies: list[str]) -> None:
                self.session_id = "sess-leak"
                self._replies = list(replies)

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
                del messages, options, cancel_event, trace, timeout_s
                text = self._replies.pop(0)
                yield BasaltDelta(text=text, finished=True, finish_reason="stop")

        desktop = FakeDesktop()
        inference = _ScriptedInference(
            [
                r"""«type!"bash '/a/b.sh'\"›key!return›noop!›note!"»""",
                '«done!"ok"»',
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))

        res = await session.run_task("run script")
        self.assertEqual(res.status, "done")
        self.assertEqual(desktop.executed[0], RilText("bash '/a/b.sh'"))
        self.assertEqual(session.history.turns[0].reply, """«type!"bash '/a/b.sh'"»""")

        desktop2 = FakeDesktop()
        inference2 = _ScriptedInference(
            [
                r"""«type!"bash '/a/b.sh'\"</think>"»""",
                '«done!"ok"»',
            ]
        )
        session2 = AgentSession(desktop2, inference2, config=HarnessConfig(settle_ms=0))
        res2 = await session2.run_task("run script 2")
        self.assertEqual(res2.status, "done")
        self.assertEqual(desktop2.executed[0], RilText("bash '/a/b.sh'"))
        self.assertEqual(session2.history.turns[0].reply, """«type!"bash '/a/b.sh'"»""")


if __name__ == "__main__":
    unittest.main()
