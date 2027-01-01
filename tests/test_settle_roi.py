"""Unit tests for SSE-settle overlap, ROI fast-wakeup, focus extraction, and new config keys."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from app.cli_args import build_harness_config, parse_cli_args
from app.config import load_app_config
from core.types import RilEvent
from engine.pacer import SettlePlan
from engine.settle import adjust_plan_for_elapsed, extract_focus_point, wait_for_settled_frame


@dataclass(frozen=True, slots=True)
class _RoiFrame:
    changed: bool
    roi_changed: bool | None = None
    changed_pct: float | None = None


class SettleRoiTests(unittest.IsolatedAsyncioTestCase):
    def test_adjust_plan_for_elapsed_subtracts_without_negative(self) -> None:
        plan = SettlePlan(initial_ms=25, max_wait_ms=160, poll_ms=25, debounce_ms=15)
        adj = adjust_plan_for_elapsed(plan, 18.7)
        self.assertEqual(adj.initial_ms, 7)
        self.assertEqual(adj.max_wait_ms, 142)
        zeroed = adjust_plan_for_elapsed(plan, 500.0)
        self.assertEqual(zeroed.initial_ms, 0)
        self.assertEqual(zeroed.max_wait_ms, 0)

    def test_extract_focus_point_handles_pointer_actions(self) -> None:
        self.assertEqual(extract_focus_point(RilEvent("click", ("120", "340")), None), (120, 340))
        self.assertEqual(extract_focus_point(RilEvent("click"), (500, 600)), (500, 600))
        self.assertEqual(
            extract_focus_point(RilEvent("scroll", ("-5", "300", "400")), None), (300, 400)
        )
        self.assertEqual(
            extract_focus_point(RilEvent("drag", ("10", "20", "80", "90")), None), (80, 90)
        )
        self.assertIsNone(extract_focus_point(RilEvent("key", ("return",)), (500, 500)))

    async def test_major_changed_pct_skips_debounce_even_without_roi(self) -> None:
        probes = 0
        encoded = 0

        def _probe() -> _RoiFrame:
            nonlocal probes
            probes += 1
            return _RoiFrame(changed=True, roi_changed=False, changed_pct=0.05)

        def _encode() -> _RoiFrame:
            nonlocal encoded
            encoded += 1
            return _RoiFrame(changed=True, roi_changed=False, changed_pct=0.05)

        plan = SettlePlan(
            initial_ms=0, max_wait_ms=200, poll_ms=20, debounce_ms=50, mode="first_change"
        )
        res = await wait_for_settled_frame(
            _probe, asyncio.Event(), plan, probe_fn=_probe, encode_cached_fn=_encode
        )
        self.assertIsNotNone(res)
        self.assertEqual(probes, 1)
        self.assertEqual(encoded, 1)

    async def test_minor_changed_pct_keeps_debounce_even_when_roi_changed(self) -> None:
        probes = 0
        encoded = 0

        def _probe() -> _RoiFrame:
            nonlocal probes
            probes += 1
            return _RoiFrame(changed=True, roi_changed=True, changed_pct=0.007)

        def _encode() -> _RoiFrame:
            nonlocal encoded
            encoded += 1
            return _RoiFrame(changed=True, roi_changed=True, changed_pct=0.007)

        plan = SettlePlan(
            initial_ms=0, max_wait_ms=200, poll_ms=20, debounce_ms=10, mode="first_change"
        )
        res = await wait_for_settled_frame(
            _probe, asyncio.Event(), plan, probe_fn=_probe, encode_cached_fn=_encode
        )
        self.assertIsNotNone(res)
        self.assertEqual(probes, 2)
        self.assertEqual(encoded, 1)

    async def test_missing_changed_pct_keeps_debounce_fallback(self) -> None:
        probes = 0

        def _probe() -> _RoiFrame:
            nonlocal probes
            probes += 1
            return _RoiFrame(changed=True, roi_changed=True, changed_pct=None)

        plan = SettlePlan(
            initial_ms=0, max_wait_ms=200, poll_ms=20, debounce_ms=10, mode="first_change"
        )
        res = await wait_for_settled_frame(_probe, asyncio.Event(), plan, probe_fn=_probe)
        self.assertIsNotNone(res)
        self.assertEqual(probes, 2)

    def test_config_and_cli_parse_new_session_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "test.toml"
            cfg_file.write_text("", encoding="utf-8")
            app_cfg = load_app_config(cfg_file)
            self.assertEqual((app_cfg.thumb_w, app_cfg.thumb_h), (512, 288))
            self.assertTrue(app_cfg.voice_prime)
            self.assertEqual(app_cfg.cursor_park, "direct")
            self.assertEqual(app_cfg.windows_click_mode, "mouse")

            args = parse_cli_args(
                [
                    "chat",
                    "--config",
                    str(cfg_file),
                    "--no-thumbs",
                    "--no-voice-prime",
                    "--cursor-park",
                    "task",
                    "--windows-click",
                    "pen",
                ]
            )
            hcfg = build_harness_config(args)
            self.assertEqual((hcfg.thumb_w, hcfg.thumb_h), (0, 0))
        self.assertFalse(hcfg.voice_prime)
        self.assertEqual(hcfg.cursor_park, "task")
        self.assertEqual(hcfg.windows_click_mode, "pen")

    def test_parse_cli_args_reads_config_flag_from_sys_argv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "custom.toml"
            cfg_path.write_text(
                '[app]\nmonitor = "DP-1"\n[session]\ncursor_park = "task"\n',
                encoding="utf-8",
            )
            with mock.patch.object(sys, "argv", ["app", "chat", "--config", str(cfg_path)]):
                args = parse_cli_args(None)
        self.assertEqual(args.monitor, "DP-1")
        self.assertEqual(args.cursor_park, "task")
        for mode in ("direct", "task", "action"):
            parsed = parse_cli_args(["chat", "--cursor-park", mode])
            self.assertEqual(parsed.cursor_park, mode)
