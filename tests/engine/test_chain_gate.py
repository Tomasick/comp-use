"""Unit tests for inter-step focus-gate probing and chain-abort (`src/engine/chain_gate.py`)."""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from adapters.desktop.types import CapturedFrame, ExecResult
from core.coords import compute_letterbox
from core.trace import TurnTrace
from core.types import HarnessConfig, LetterboxSpec, MonitorGeometry, RilEvent, RilStep, RilText
from engine.chain_gate import ChainGateDeps, classify_chain_gate, wait_chain_gate
from engine.input_guard import BridgeInputGuard


@dataclass(frozen=True, slots=True)
class _FakeProbe:
    changed: bool
    roi_changed: bool | None = None
    changed_pct: float | None = 0.0


class _GateDesktop:
    def __init__(self, probes: list[_FakeProbe]) -> None:
        self.monitor = MonitorGeometry(name="DP-1", physical_w=1920, physical_h=1080)
        self.box = compute_letterbox(self.monitor)
        self.probes = list(probes)
        self.calls = 0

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
        self.calls += 1
        p = self.probes.pop(0) if self.probes else _FakeProbe(changed=False)
        return CapturedFrame(
            path=None,
            changed=p.changed,
            taken_ms=1.0,
            pointer=(500, 500),
            monitor=self.monitor,
            box=self.box,
            roi_changed=p.roi_changed,
            changed_pct=p.changed_pct,
        )

    def execute(self, step: RilStep, *, typing_delay_ms: int = 0) -> ExecResult:
        del step, typing_delay_ms
        return ExecResult()

    def release_all(self) -> None:
        return None


class ChainGateTest(unittest.IsolatedAsyncioTestCase):
    def test_classify_chain_gate_modes(self) -> None:
        cfg_off = HarnessConfig(settle_ms=0)
        self.assertEqual(
            classify_chain_gate(RilEvent("key", ("super", "space")), RilText("tg"), cfg_off).mode,
            "none",
        )
        cfg = HarnessConfig(
            settle_ms=25, chain_opener_gate_ms=320, chain_focus_gate_ms=180, chain_step_gap_ms=25
        )
        for opener in (
            RilEvent("key", ("super", "space")),
            RilEvent("key", ("ctrl", "t")),
            RilEvent("key", ("alt", "tab")),
            RilEvent("double", ("100", "200")),
        ):
            plan = classify_chain_gate(opener, RilText("abc"), cfg)
            self.assertEqual((plan.mode, plan.abort_on_no_change), ("strict_opener", True))
            self.assertEqual(plan.max_wait_ms, 320)

        click_to_type = classify_chain_gate(RilEvent("click", ("100", "200")), RilText("hi"), cfg)
        self.assertEqual(
            (click_to_type.mode, click_to_type.abort_on_no_change), ("soft_focus", True)
        )
        ctrl_l_to_type = classify_chain_gate(RilEvent("key", ("ctrl", "l")), RilText("url"), cfg)
        self.assertEqual(
            (ctrl_l_to_type.mode, ctrl_l_to_type.abort_on_no_change), ("soft_focus", False)
        )
        direct = classify_chain_gate(RilEvent("key", ("ctrl", "a")), RilText("hi"), cfg)
        self.assertEqual(
            (direct.mode, direct.initial_ms, direct.abort_on_no_change), ("direct", 25, False)
        )

    async def test_fast_exit_when_screen_changes_on_first_probe(self) -> None:
        desk = _GateDesktop([_FakeProbe(changed=True, roi_changed=True, changed_pct=0.2)])
        cfg = HarnessConfig(settle_ms=25, chain_opener_gate_ms=200)
        deps = ChainGateDeps(desk, BridgeInputGuard(desk), asyncio.Event(), cfg, lambda: 0.0)
        trace = TurnTrace("T001")
        err = await wait_chain_gate(
            deps,
            RilEvent("key", ("super", "space")),
            RilText("telegram"),
            step_idx=1,
            pointer=(500, 500),
            trace=trace,
        )
        self.assertIsNone(err)
        self.assertEqual(desk.calls, 1)
        self.assertTrue(any(s["name"] == "chain_gate" for s in trace.spans))

    async def test_aborts_strict_opener_and_click_to_type_when_no_ui_change(self) -> None:
        now = 0.0

        def clock() -> float:
            nonlocal now
            now += 25.0
            return now

        desk = _GateDesktop([_FakeProbe(changed=False, roi_changed=False, changed_pct=0.0)])
        cfg = HarnessConfig(
            settle_ms=25, chain_opener_gate_ms=30, chain_focus_gate_ms=30, min_frame_diff_pct=0.03
        )
        deps = ChainGateDeps(desk, BridgeInputGuard(desk), asyncio.Event(), cfg, clock)

        err1 = await wait_chain_gate(
            deps,
            RilEvent("key", ("super", "space")),
            RilText("telegram"),
            step_idx=1,
            pointer=(500, 500),
            trace=TurnTrace("T001"),
        )
        self.assertIsNotNone(err1)
        assert err1 is not None
        self.assertIn("chain aborted after step 1", err1)
        self.assertIn("key!super,space", err1)

        err2 = await wait_chain_gate(
            deps,
            RilEvent("click", ("100", "200")),
            RilText("hello"),
            step_idx=1,
            pointer=(100, 200),
            trace=TurnTrace("T002"),
        )
        self.assertIsNotNone(err2)
        assert err2 is not None
        self.assertIn("click!100,200", err2)

    async def test_cancel_event_returns_none_immediately(self) -> None:
        desk = _GateDesktop([_FakeProbe(changed=False)])
        cancel = asyncio.Event()
        cancel.set()
        cfg = HarnessConfig(settle_ms=25, chain_opener_gate_ms=300)
        deps = ChainGateDeps(desk, BridgeInputGuard(desk), cancel, cfg, lambda: 0.0)
        err = await wait_chain_gate(
            deps,
            RilEvent("key", ("super", "space")),
            RilText("telegram"),
            step_idx=1,
            pointer=(500, 500),
            trace=TurnTrace("T001"),
        )
        self.assertIsNone(err)
        self.assertEqual(desk.calls, 0)


if __name__ == "__main__":
    unittest.main()
