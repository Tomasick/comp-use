"""Unit tests for repetition-loop recovery and Basalt sampling propagation in `AgentSession`."""

from __future__ import annotations

import unittest

from adapters.basalt_proto import BasaltDelta
from core.types import HarnessConfig
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop, ScriptedInference


class SessionLoopAndSamplingTest(unittest.IsolatedAsyncioTestCase):
    async def test_sampling_and_penalties_propagate_to_basalt_options(self) -> None:
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [[BasaltDelta(text='«done!"ok"»', finished=True, finish_reason="stop")]]
        )
        cfg = HarnessConfig(
            effort="low",
            temperature=0.35,
            thinking_temperature=0.65,
            frequency_penalty=0.2,
            presence_penalty=0.05,
            repetition_penalty=1.02,
            penalty_last_n=96,
            reasoning_budget_tokens=160,
            settle_ms=0,
        )
        await AgentSession(desktop, inference, config=cfg).run_task("Check options")
        opts = inference.options[0]
        self.assertEqual(
            (opts.effort, opts.temperature, opts.max_tokens, opts.reasoning_budget_tokens),
            ("low", 0.35, 1024, 160),
        )
        self.assertEqual(
            (
                opts.thinking_temperature,
                opts.frequency_penalty,
                opts.presence_penalty,
                opts.repetition_penalty,
                opts.penalty_last_n,
            ),
            (0.65, 0.2, 0.05, 1.02, 96),
        )

    async def test_streaming_repetition_loop_aborts_sanitizes_and_recovers(self) -> None:
        d = BasaltDelta
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [d(text="«click!10,20»", finished=True, finish_reason="stop")],
                [
                    d(text='«type!"hyprctl clients | grep -i class\\"'),
                    *[d(text=' | head -30\\"') for _ in range(12)],
                    d(text='"»', finished=True, finish_reason="length"),
                ],
                [d(text='«done!"recovered"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        res = await session.run_task("Find telegram")
        self.assertEqual((res.status, res.text, len(res.turns)), ("done", "recovered", 3))
        self.assertEqual(session.history.turns[0].reply, "«click!10,20»")
        self.assertNotIn("head -30", session.history.turns[1].reply)
        self.assertLess(inference.drained.count(True), 3)
        self.assertIn("repetition loop aborted", str(inference.calls[2][-1]["content"]))
        self.assertFalse(any("head -30" in str(step) for step in desktop.executed))

    async def test_timeout_and_max_turns_release_held_inputs(self) -> None:
        desktop = FakeDesktop()
        inf_max = ScriptedInference(
            [
                [BasaltDelta(text="«keydown!ctrl»", finished=True, finish_reason="stop")],
                [BasaltDelta(text="«noop!»", finished=True, finish_reason="stop")],
            ]
        )
        res = await AgentSession(desktop, inf_max, config=HarnessConfig(settle_ms=0)).run_task(
            "Hold forever", max_turns=2
        )
        self.assertEqual(res.status, "max_turns")
        self.assertGreaterEqual(desktop.released, 1)

        now = [0.0]

        def _clock() -> float:
            now[0] += 600.0
            return now[0]

        desktop2 = FakeDesktop()
        inf_to = ScriptedInference(
            [[BasaltDelta(text="«mousedown!10,20»", finished=True, finish_reason="stop")]]
        )
        res2 = await AgentSession(
            desktop2, inf_to, config=HarnessConfig(settle_ms=0), clock_ms=_clock
        ).run_task("Timeout test", timeout_s=0.1)
        self.assertEqual(res2.status, "timeout")
        self.assertGreaterEqual(desktop2.released, 1)

    async def test_long_non_repeating_length_reply_preserved_in_history(self) -> None:
        long_reply = (
            '«type!"Привет! Это осмысленное длинное сообщение без повторяющихся циклов. '
            "В нём описаны настройки локального агента, параметры температуры и штрафов "
            "Basalt, а также проверка того, что история сохраняет полезный текст полностью "
            'даже при finish_reason=length."»'
        )
        desktop = FakeDesktop()
        inference = ScriptedInference(
            [
                [BasaltDelta(text=long_reply, finished=True, finish_reason="length")],
                [BasaltDelta(text='«done!"ok"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        res = await session.run_task("Write long text")
        self.assertEqual(res.status, "done")
        self.assertEqual(session.history.turns[0].reply, long_reply)
        self.assertIsNone(res.turns[0].error)


if __name__ == "__main__":
    unittest.main()
