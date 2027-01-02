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

    def test_first_turn_only_and_fast_modes(self) -> None:
        click = RilEvent("click", ("500", "500"))
        pol = DynamicThinkingPolicy(enabled=True, mode="first_turn_only")
        d0 = pol.decide(pending_text="Open browser", last_event=None, frame=_Frame(True))
        self.assertFalse(d0.suppress_thinking)
        self.assertEqual(d0.reason, "new_utterance")
        d1 = pol.decide(pending_text="", last_event=click, frame=_Frame(True))
        self.assertTrue(d1.suppress_thinking)
        self.assertEqual(d1.reason, "routine_followup")
        # Error triggers recovery thinking
        d_err = pol.decide(pending_text="", last_event=click, frame=_Frame(True), last_error="bad")
        self.assertFalse(d_err.suppress_thinking)
        self.assertEqual(d_err.reason, "error_recovery")
        # 2 consecutive no-effect turns trigger stuck_recovery
        self.assertTrue(
            pol.decide(pending_text="", last_event=click, frame=_Frame(False)).suppress_thinking
        )
        d_stuck = pol.decide(pending_text="", last_event=click, frame=_Frame(False))
        self.assertFalse(d_stuck.suppress_thinking)
        self.assertEqual(d_stuck.reason, "stuck_recovery")

        fast = DynamicThinkingPolicy(enabled=True, mode="fast")
        df0 = fast.decide(pending_text="Click OK", last_event=None, frame=_Frame(True))
        self.assertTrue(df0.suppress_thinking)
        self.assertEqual(df0.reason, "fast_mode")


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
        cfg = HarnessConfig(effort="low", dynamic_thinking=True, settle_ms=0, click_settle_ms=0)
        res = await AgentSession(_SeqDesktop(), inf, config=cfg).run_task("Click Ask")
        self.assertEqual((res.status, [o.effort for o in inf.options]), ("done", ["low"] * 3))
        self.assertEqual([o.logit_bias for o in inf.options], [None, {"248069": 100.0}, None])
        self.assertEqual(
            (inf.options[1].thinking_temperature, inf.options[1].reasoning_budget_tokens),
            (None, None),
        )
        self.assertEqual(
            [t["meta"]["thinking_suppressed"] for t in res.traces], [False, True, False]
        )
        self.assertEqual(res.traces[1]["meta"]["thinking_reason"], "pointer_miss_retry")

    async def test_equal_thinking_and_answer_temp_omits_thinking_temperature(self) -> None:
        from core.trace import TurnTrace
        from engine.thinking_policy import ThinkingContext

        pol = DynamicThinkingPolicy(enabled=True, mode="sniper")
        inf = _TokenizedInference([], think_close_id=248069)
        ctx = ThinkingContext("Click Ask", None, _Frame(True))

        eq_cfg = HarnessConfig(
            effort="low", dynamic_thinking=True, temperature=0.1, thinking_temperature=0.1
        )
        opts_eq = pol.build_options(eq_cfg, "root ::= 'a'", inf, TurnTrace("T1"), ctx)
        self.assertIsNone(opts_eq.thinking_temperature)
        self.assertEqual(opts_eq.reasoning_budget_tokens, eq_cfg.reasoning_budget_tokens)

        diff_cfg = HarnessConfig(
            effort="low", dynamic_thinking=True, temperature=0.1, thinking_temperature=0.6
        )
        opts_diff = pol.build_options(diff_cfg, "root ::= 'a'", inf, TurnTrace("T2"), ctx)
        self.assertEqual(opts_diff.thinking_temperature, 0.6)
        self.assertEqual(opts_diff.reasoning_budget_tokens, diff_cfg.reasoning_budget_tokens)

    def test_detect_no_effect_loop_flags_scroll_sign_and_generic_repeats(self) -> None:
        from engine.history_models import SCREEN_UNCHANGED_MARKER, HistoryTurn
        from engine.thinking_policy import detect_no_effect_loop

        t_up_1 = HistoryTurn("f0.bmp", "scroll", "dt=0.1s", "«scroll!5,500,500»")
        t_up_2 = HistoryTurn(None, "", f"dt=0.1s {SCREEN_UNCHANGED_MARKER}", "«scroll!5,500,500»")
        self.assertIsNone(detect_no_effect_loop([t_up_1], False))
        hint_up = detect_no_effect_loop([t_up_1, t_up_2], False)
        self.assertIsNotNone(hint_up)
        self.assertIn("2x", hint_up or "")
        self.assertIn("negative=down, positive=up", hint_up or "")
        self.assertIn("top boundary", hint_up or "")
        self.assertIsNone(detect_no_effect_loop([t_up_1, t_up_2], True))

        t_dn_1 = HistoryTurn("f0.bmp", "", "dt=0.1s", "«scroll!-5,500,500»")
        t_dn_2 = HistoryTurn(None, "", f"dt=0.1s {SCREEN_UNCHANGED_MARKER}", "«scroll!-5,500,500»")
        self.assertIn("bottom boundary", detect_no_effect_loop([t_dn_1, t_dn_2], False) or "")

        t_ck_1 = HistoryTurn("f0.bmp", "", "dt=0.1s", "«click!300,400»")
        t_ck_2 = HistoryTurn(None, "", f"dt=0.1s {SCREEN_UNCHANGED_MARKER}", "«click!300,400»")
        self.assertIn("do NOT repeat", detect_no_effect_loop([t_ck_1, t_ck_2], False) or "")

        t_np_1 = HistoryTurn("f0.bmp", "", "dt=0.1s", "«noop!»")
        t_np_2 = HistoryTurn(None, "", f"dt=0.1s {SCREEN_UNCHANGED_MARKER}", "«noop!»")
        self.assertIsNone(detect_no_effect_loop([t_np_1, t_np_2], False))

    def test_build_options_loop_recovery_boosts_sampling_and_keeps_thinking(self) -> None:
        from core.trace import TurnTrace
        from engine.thinking_policy import ThinkingContext

        pol = DynamicThinkingPolicy(enabled=True, mode="sniper")
        inf = _TokenizedInference([], think_close_id=248069)
        ctx = ThinkingContext(
            "go", None, _Frame(False), None, "«scroll!5,500,500» had no effect 2x"
        )
        cfg = HarnessConfig(
            effort="low", temperature=0.1, presence_penalty=0.0, repetition_penalty=1.0
        )
        tr = TurnTrace("T9")
        opts = pol.build_options(cfg, "root ::= 'a'", inf, tr, ctx)
        self.assertIsNone(opts.logit_bias)
        self.assertGreaterEqual(opts.temperature, 0.5)
        self.assertGreaterEqual(opts.presence_penalty, 0.5)
        self.assertGreaterEqual(opts.repetition_penalty, 1.05)
        self.assertEqual(tr.meta["loop_recovery"], True)

    def test_goal_checkpoint_and_loop_recovery_budget(self) -> None:
        from core.trace import TurnTrace
        from engine.thinking_policy import LOOP_RECOVERY_BUDGET, ThinkingContext

        inf = _TokenizedInference([], think_close_id=248069)
        cfg = HarnessConfig(effort="low", temperature=0.1, reasoning_budget_tokens=40)
        pol = DynamicThinkingPolicy(enabled=True, mode="first_turn_only")
        tr_cp = TurnTrace("T6")
        opts_cp = pol.build_options(
            cfg,
            "root ::= 'a'",
            inf,
            tr_cp,
            ThinkingContext("", None, _Frame(True), checkpoint_due=True),
        )
        self.assertIsNone(opts_cp.logit_bias)
        self.assertEqual(tr_cp.meta["thinking_reason"], "goal_checkpoint")
        self.assertEqual(opts_cp.reasoning_budget_tokens, 40)

        fast = DynamicThinkingPolicy(enabled=True, mode="fast")
        tr_fast = TurnTrace("T6f")
        opts_fast = fast.build_options(
            cfg,
            "root ::= 'a'",
            inf,
            tr_fast,
            ThinkingContext("", None, _Frame(True), checkpoint_due=True),
        )
        self.assertEqual(opts_fast.logit_bias, {"248069": 100.0})

        tr_lr = TurnTrace("T7")
        opts_lr = pol.build_options(
            cfg,
            "root ::= 'a'",
            inf,
            tr_lr,
            ThinkingContext("", None, _Frame(True), loop_hint="cycle"),
        )
        self.assertEqual(opts_lr.reasoning_budget_tokens, LOOP_RECOVERY_BUDGET)

    async def test_session_injects_loop_hint_and_boosts_sampling_on_repeat(self) -> None:
        d, base = BasaltDelta, FakeDesktop()
        m, b = base.monitor, base.box
        seq = [
            CapturedFrame("f1.bmp", True, 5.0, (500, 500), m, b),
            CapturedFrame(None, False, 1.0, (500, 500), m, b),
            CapturedFrame(None, False, 1.0, (500, 500), m, b),
        ]

        class _StaticDesktop(FakeDesktop):
            def __init__(self) -> None:
                super().__init__()
                self._i = 0

            def capture(self, **kw: Any) -> CapturedFrame:
                f = seq[min(self._i, len(seq) - 1)]
                self._i += 0 if (kw.get("probe_only") or kw.get("encode_cached")) else 1
                return f

        inf = _TokenizedInference(
            [
                [d(text="«scroll!5,500,500»", finished=True, finish_reason="stop")],
                [d(text="«scroll!5,500,500»", finished=True, finish_reason="stop")],
                [d(text='«done!"stuck"»', finished=True, finish_reason="stop")],
            ],
            think_close_id=248069,
        )
        cfg = HarnessConfig(effort="low", temperature=0.1, settle_ms=0, scroll_settle_ms=0)
        res = await AgentSession(_StaticDesktop(), inf, config=cfg).run_task("scroll")
        self.assertEqual(res.status, "done")
        third_user = inf.calls[2][-1]["content"]
        self.assertIn("err=«scroll!5,500,500» had no effect 2x", str(third_user))
        self.assertIsNone(inf.options[2].logit_bias)
        self.assertGreaterEqual(inf.options[2].temperature, 0.5)
        self.assertGreaterEqual(inf.options[2].presence_penalty, 0.5)


if __name__ == "__main__":
    unittest.main()
