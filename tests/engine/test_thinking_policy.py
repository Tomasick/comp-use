"""Unit and integration tests for `DynamicThinkingPolicy` (Layer 2)."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any

from adapters.basalt_proto import BasaltDelta
from adapters.desktop.types import CapturedFrame
from core.types import HarnessConfig, RilEvent
from engine.session import AgentSession
from engine.thinking_policy import DynamicThinkingPolicy, is_pointer_no_effect
from tests.engine.test_session import FakeDesktop, ScriptedInference


@dataclass(frozen=True, slots=True)
class _Frame:
    changed: bool
    roi_changed: bool | None = None
    changed_pct: float | None = None


class ThinkingPolicyTest(unittest.TestCase):
    def test_is_pointer_no_effect_handles_cursor_move_noise(self) -> None:
        click = RilEvent("click", ("500", "500"))
        key = RilEvent("key", ("return",))
        self.assertTrue(is_pointer_no_effect(click, _Frame(False)))
        self.assertTrue(
            is_pointer_no_effect(click, _Frame(True, roi_changed=False, changed_pct=0.007))
        )
        self.assertFalse(
            is_pointer_no_effect(click, _Frame(True, roi_changed=False, changed_pct=0.05))
        )
        self.assertFalse(
            is_pointer_no_effect(click, _Frame(True, roi_changed=True, changed_pct=0.007))
        )
        self.assertFalse(is_pointer_no_effect(key, _Frame(False)))
        self.assertFalse(is_pointer_no_effect(None, _Frame(False)))

    def test_miss_triggers_sniper_up_to_cap_then_resets(self) -> None:
        pol = DynamicThinkingPolicy(enabled=True, max_sniper_streak=2)
        click = RilEvent("click", ("694", "451"))

        d0 = pol.decide(pending_text="Click Ask", last_event=None, frame=_Frame(True))
        self.assertFalse(d0.suppress_thinking)
        self.assertEqual(d0.reason, "new_utterance")

        d1 = pol.decide(pending_text="", last_event=click, frame=_Frame(False))
        self.assertTrue(d1.suppress_thinking)
        self.assertEqual(d1.reason, "pointer_miss_retry")

        d2 = pol.decide(
            pending_text="",
            last_event=click,
            frame=_Frame(True, roi_changed=False, changed_pct=0.01),
        )
        self.assertTrue(d2.suppress_thinking)
        self.assertEqual(d2.reason, "pointer_miss_retry")

        d3 = pol.decide(pending_text="", last_event=click, frame=_Frame(False))
        self.assertFalse(d3.suppress_thinking)
        self.assertEqual(d3.reason, "sniper_cap_reset")

    def test_delayed_miss_after_noop_and_recovery(self) -> None:
        pol = DynamicThinkingPolicy(enabled=True, max_sniper_streak=2)
        click = RilEvent("click", ("694", "451"))
        noop = RilEvent("noop")

        self.assertTrue(
            pol.decide(pending_text="", last_event=click, frame=_Frame(False)).suppress_thinking
        )
        # Noop with still no effect keeps sniper active.
        d_wait = pol.decide(pending_text="", last_event=noop, frame=_Frame(False))
        self.assertTrue(d_wait.suppress_thinking)
        self.assertEqual(d_wait.reason, "pointer_miss_retry")
        # Delayed effect finally arrives -> exit sniper.
        d_ok = pol.decide(pending_text="", last_event=noop, frame=_Frame(True, roi_changed=True))
        self.assertFalse(d_ok.suppress_thinking)
        self.assertEqual(d_ok.reason, "delayed_effect")

    def test_disabled_or_new_utterance_resets(self) -> None:
        off = DynamicThinkingPolicy(enabled=False)
        d = off.decide(
            pending_text="", last_event=RilEvent("click", ("1", "1")), frame=_Frame(False)
        )
        self.assertFalse(d.suppress_thinking)
        self.assertEqual(d.reason, "disabled")

        pol = DynamicThinkingPolicy(enabled=True)
        pol.decide(pending_text="", last_event=RilEvent("click", ("1", "1")), frame=_Frame(False))
        self.assertEqual(pol.sniper_streak, 1)
        d_new = pol.decide(
            pending_text="Actually open terminal",
            last_event=RilEvent("click", ("1", "1")),
            frame=_Frame(False),
        )
        self.assertFalse(d_new.suppress_thinking)
        self.assertEqual(d_new.reason, "new_utterance")
        self.assertEqual(pol.sniper_streak, 0)


class _TokenizedInference(ScriptedInference):
    def __init__(self, scripts: list[list[BasaltDelta]], think_close_id: int = 151668) -> None:
        super().__init__(scripts)
        self.think_close_token_id = think_close_id


class DynamicThinkingSessionTest(unittest.IsolatedAsyncioTestCase):
    async def test_session_switches_logit_bias_without_changing_effort(self) -> None:
        d, base = BasaltDelta, FakeDesktop()
        m, b = base.monitor, base.box

        def _cf(
            p: str, ptr: tuple[int, int], roi: bool | None = None, pct: float | None = None
        ) -> CapturedFrame:
            return CapturedFrame(p, True, 5.0, ptr, m, b, roi_changed=roi, changed_pct=pct)

        seq = [
            _cf("f1.bmp", (200, 200)),
            _cf("f2.bmp", (694, 451), roi=False, pct=0.01),
            _cf("f3.bmp", (592, 452), roi=True, pct=0.2),
        ]

        class _SeqDesktop(FakeDesktop):
            def __init__(self) -> None:
                super().__init__()
                self._i = 0

            def capture(self, **kw: Any) -> CapturedFrame:
                f = seq[min(self._i, len(seq) - 1)]
                self._i += 0 if (kw.get("probe_only") or kw.get("encode_cached")) else 1
                return f

        inf = _TokenizedInference(
            [
                [d(text="«click!694,451»", finished=True, finish_reason="stop")],
                [d(text="«click!592,452»", finished=True, finish_reason="stop")],
                [d(text='«done!"ok"»', finished=True, finish_reason="stop")],
            ],
            think_close_id=248069,
        )
        cfg = HarnessConfig(
            effort="low",
            dynamic_thinking=True,
            settle_ms=0,
            click_settle_ms=0,
            min_frame_diff_pct=0.03,
        )
        res = await AgentSession(_SeqDesktop(), inf, config=cfg).run_task("Click Ask")
        self.assertEqual(res.status, "done")
        self.assertEqual([o.effort for o in inf.options], ["low", "low", "low"])
        self.assertIsNone(inf.options[0].logit_bias)
        self.assertEqual(inf.options[1].logit_bias, {"248069": 100.0})
        self.assertIsNone(inf.options[2].logit_bias)
        self.assertEqual(
            [t["meta"]["thinking_suppressed"] for t in res.traces], [False, True, False]
        )
        self.assertEqual(res.traces[1]["meta"]["thinking_reason"], "pointer_miss_retry")


if __name__ == "__main__":
    unittest.main()
