"""Unit tests for non-blocking live HUD event emission from `AgentSession`."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from adapters.desktop.types import CapturedFrame, ExecResult
from core.hud_protocol import (
    HudEvent,
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudStateEvent,
    HudStepEvent,
    HudTaskResultEvent,
)
from core.types import HarnessConfig, LetterboxSpec, MonitorGeometry, RilEvent, RilStep
from engine.ports import SessionHooks
from engine.session import AgentSession


class _FakeDesktop:
    def __init__(self) -> None:
        self.monitor = MonitorGeometry("DP-1", 2560, 1440, scale=1.0, x=0, y=0, focused=True)
        self.box = LetterboxSpec(1280, 736, 1280, 720, 0, 0, scale=0.5)
        self.steps: list[RilStep] = []
        self.released = 0

    def refresh_monitors(self) -> tuple[MonitorGeometry, LetterboxSpec]:
        return (self.monitor, self.box)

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
        return CapturedFrame(
            path="fake.bmp",
            changed=True,
            taken_ms=5.0,
            monitor=self.monitor,
            box=self.box,
            pointer=(640, 360),
        )

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        del typing_delay_ms
        self.steps.append(step)
        return ExecResult()

    def release_all(self) -> None:
        self.released += 1


class _FakeInference:
    def __init__(self, turns: list[list[BasaltDelta]]) -> None:
        self.session_id = "s-1"
        self._turns = turns
        self._idx = 0

    def new_session(self) -> str:
        self.session_id = "s-2"
        return self.session_id

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: Any = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        del messages, options, cancel_event, trace, timeout_s
        deltas = self._turns[self._idx]
        self._idx += 1
        for d in deltas:
            yield d


class _CursorDesktop(_FakeDesktop):
    def __init__(self) -> None:
        super().__init__()
        self.box = LetterboxSpec(1280, 720, 1280, 720, 0, 0, scale=0.5)
        self.pointer: tuple[int, int] | None = None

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
        return CapturedFrame("fake.bmp", True, 5.0, self.pointer, self.monitor, self.box)

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        res = super().execute(step, typing_delay_ms=typing_delay_ms)
        if isinstance(step, RilEvent) and step.name == "move" and len(step.args) >= 2:
            self.pointer = (int(step.args[0]), int(step.args[1]))
        return res


class SessionHudEmitTests(unittest.TestCase):
    def test_emits_reasoning_step_streamed_answer_and_result(self) -> None:
        turns = [
            [
                BasaltDelta(reasoning="Вижу кнопку."),
                BasaltDelta(
                    text="«click!100,200»", finished=True, prompt_tokens=100, cached_tokens=50
                ),
            ],
            [
                BasaltDelta(text='«done!"Готово, '),
                BasaltDelta(text='открыл."»', finished=True, prompt_tokens=100, cached_tokens=90),
            ],
        ]
        session = AgentSession(
            _FakeDesktop(), _FakeInference(turns), config=HarnessConfig(settle_ms=0, effort="low")
        )
        events: list[HudEvent] = []
        session.set_hooks(SessionHooks(on_hud_event=events.append))
        result = asyncio.run(session.run_task("Открой окно"))
        self.assertEqual((result.status, result.text), ("done", "Готово, открыл."))
        reasoning = [
            e.delta for e in events if isinstance(e, HudLlmDeltaEvent) and e.channel == "reasoning"
        ]
        answers = [
            e.delta for e in events if isinstance(e, HudLlmDeltaEvent) and e.channel == "answer"
        ]
        steps = [e for e in events if isinstance(e, HudStepEvent)]
        results = [e for e in events if isinstance(e, HudTaskResultEvent)]
        self.assertEqual(reasoning, ["Вижу кнопку."])
        self.assertEqual("".join(answers), "Готово, открыл.")
        self.assertEqual((steps[0].action_kind, steps[0].label), ("click", "Click (100, 200)"))
        self.assertEqual((steps[0].cursor_x, steps[0].cursor_y), (100.0, 200.0))
        self.assertEqual(
            (len(results), results[0].status, results[0].turns, results[0].cache_hit_pct),
            (1, "done", 2, 70.0),
        )
        self.assertTrue(any(isinstance(e, HudStateEvent) and e.state == "thinking" for e in events))

    def test_bare_click_reuses_pointer_after_move(self) -> None:
        desktop = _CursorDesktop()
        turns = [
            [BasaltDelta(text="«click!»", finished=True)],
            [BasaltDelta(text="«move!500,500»", finished=True)],
            [BasaltDelta(text="«right!500,500»", finished=True)],
            [BasaltDelta(text="«click!»", finished=True)],
            [BasaltDelta(text='«done!"ОК"»', finished=True)],
        ]
        session = AgentSession(desktop, _FakeInference(turns), config=HarnessConfig(settle_ms=0))
        events: list[HudEvent] = []
        session.set_hooks(SessionHooks(on_hud_event=events.append))
        result = asyncio.run(session.run_task("Проверка"))
        self.assertEqual(result.status, "done")
        self.assertIsNotNone(result.turns[0].error)
        self.assertIn("needs X,Y", result.turns[0].error or "")
        steps = [e for e in events if isinstance(e, HudStepEvent)]
        right_step = next(s for s in steps if s.action_kind == "right")
        bare_click = next(s for s in steps if s.action_kind == "click")
        self.assertEqual((right_step.cursor_x, right_step.cursor_y), (500.0, 500.0))
        self.assertEqual((bare_click.cursor_x, bare_click.cursor_y), (500.0, 500.0))
        self.assertEqual(len(desktop.steps), 4)

    def test_hud_hook_exception_never_breaks_session(self) -> None:
        desktop = _FakeDesktop()
        inference = _FakeInference([[BasaltDelta(text='«done!"ОК"»', finished=True)]])
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))

        def _boom(_event: HudEvent) -> None:
            raise RuntimeError("hud broke")

        session.set_hooks(SessionHooks(on_hud_event=_boom))
        result = asyncio.run(session.run_task("Проверка"))
        self.assertEqual(result.status, "done")
        self.assertEqual(result.text, "ОК")

    def test_interrupt_and_reset_emit_hud_events(self) -> None:
        desktop = _FakeDesktop()
        inference = _FakeInference([])
        session = AgentSession(desktop, inference, config=HarnessConfig(settle_ms=0))
        events: list[HudEvent] = []
        session.set_hooks(SessionHooks(on_hud_event=events.append))

        session.interrupt("double_esc")
        session.reset()

        self.assertTrue(
            any(isinstance(e, HudTaskResultEvent) and e.status == "interrupted" for e in events)
        )
        self.assertTrue(any(isinstance(e, HudSessionResetEvent) for e in events))


if __name__ == "__main__":
    unittest.main()
