"""Unit tests for aspect-preserving letterbox coordinate mapping."""

from __future__ import annotations

import unittest

from core.coords import (
    DEFAULT_CANVAS_H,
    DEFAULT_CANVAS_W,
    QWEN4_VIT_FACTOR,
    compute_letterbox,
    logical_to_model,
    model_to_logical,
    validate_step_coords,
)
from core.types import HarnessConfig, LogicalPoint, MonitorGeometry, RilEvent, RilText


class CoordsTest(unittest.TestCase):
    def test_16_9_letterbox_is_full_bleed_zero_padding(self) -> None:
        for w, h in ((1920, 1080), (2560, 1440), (3840, 2160)):
            mon = MonitorGeometry(name="HDMI-A-1", physical_w=w, physical_h=h)
            box = compute_letterbox(mon)
            self.assertEqual((box.canvas_w, box.canvas_h), (DEFAULT_CANVAS_W, DEFAULT_CANVAS_H))
            self.assertEqual((box.content_w, box.content_h), (DEFAULT_CANVAS_W, DEFAULT_CANVAS_H))
            self.assertEqual((box.pad_x, box.pad_y), (0, 0))

    def test_out_of_range_clamps_to_last_logical_pixel(self) -> None:
        mon = MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080, x=0, y=180)
        box = compute_letterbox(mon)
        for my in (1000, 1050, 1200):
            pt = model_to_logical(500, my, mon, box)
            self.assertEqual(pt.y, 180 + 1079)
        for mx in (1000, 1050, 1200):
            pt = model_to_logical(mx, 500, mon, box)
            self.assertEqual(pt.x, 1919)

    def test_scaled_and_offset_monitors(self) -> None:
        mon_scaled = MonitorGeometry(
            name="DP-1", physical_w=2880, physical_h=1620, scale=1.5, x=-1920, y=0
        )
        self.assertEqual((mon_scaled.logical_w, mon_scaled.logical_h), (1920, 1080))
        box = compute_letterbox(mon_scaled)
        self.assertEqual(model_to_logical(0, 0, mon_scaled, box), LogicalPoint(-1920, 0))
        self.assertEqual(model_to_logical(1000, 1000, mon_scaled, box), LogicalPoint(-1, 1079))

        mon_125 = MonitorGeometry(name="eDP-1", physical_w=1920, physical_h=1080, scale=1.25)
        self.assertEqual((mon_125.logical_w, mon_125.logical_h), (1536, 864))
        box_125 = compute_letterbox(mon_125)
        self.assertEqual(model_to_logical(1000, 1000, mon_125, box_125), LogicalPoint(1535, 863))

    def test_non_16_9_preserves_uniform_scale(self) -> None:
        for w, h in ((1920, 1200), (3440, 1440), (1600, 1200)):
            mon = MonitorGeometry(name="TEST", physical_w=w, physical_h=h)
            box = compute_letterbox(mon)
            rx = box.content_w / mon.logical_w
            ry = box.content_h / mon.logical_h
            self.assertAlmostEqual(rx, ry, delta=0.01)
            self.assertEqual(
                box.content_w + 2 * box.pad_x,
                DEFAULT_CANVAS_W - (DEFAULT_CANVAS_W - box.content_w) % 2,
            )
            self.assertGreaterEqual(box.pad_x, 0)
            self.assertGreaterEqual(box.pad_y, 0)

    def test_logical_to_model_roundtrip_and_outside_monitor(self) -> None:
        mon = MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080, x=0, y=180)
        box = compute_letterbox(mon)
        self.assertIsNone(logical_to_model(0, 179, mon, box))
        self.assertIsNone(logical_to_model(1920, 500, mon, box))
        for gx, gy in ((0, 180), (960, 720), (1919, 1259)):
            mapped = logical_to_model(gx, gy, mon, box)
            assert mapped is not None
            back = model_to_logical(mapped[0], mapped[1], mon, box)
            self.assertLessEqual(abs(back.x - gx), 2)
            self.assertLessEqual(abs(back.y - gy), 2)

    def test_validation_and_default_config(self) -> None:
        cfg = HarnessConfig()
        self.assertEqual(
            (cfg.canvas_w, cfg.canvas_h, cfg.active_w, cfg.active_h),
            (DEFAULT_CANVAS_W, DEFAULT_CANVAS_H, None, None),
        )
        custom = HarnessConfig(canvas_w=1344, canvas_h=768)
        cbox = compute_letterbox(
            MonitorGeometry(name="OK", physical_w=2560, physical_h=1440),
            target_w=custom.canvas_w,
            target_h=custom.canvas_h,
            active_w=custom.active_w,
            active_h=custom.active_h,
        )
        self.assertEqual((cbox.canvas_w, cbox.canvas_h, cbox.pad_x, cbox.pad_y), (1344, 768, 0, 0))
        self.assertEqual((DEFAULT_CANVAS_W % 32, DEFAULT_CANVAS_H % 32), (0, 0))
        self.assertGreaterEqual(cfg.reasoning_budget_tokens, 0)
        self.assertEqual(cfg.min_press_gap_ms, 90)
        self.assertEqual(cfg.repeat_cooldown_ms, 450)
        self.assertEqual((cfg.settle_ms, cfg.click_settle_ms, cfg.scroll_settle_ms), (25, 160, 260))
        self.assertEqual(QWEN4_VIT_FACTOR, 32)
        self.assertTrue(cfg.use_grammar)
        with self.assertRaises(ValueError):
            MonitorGeometry(name="BAD", physical_w=0, physical_h=1080)
        with self.assertRaises(ValueError):
            compute_letterbox(
                MonitorGeometry(name="OK", physical_w=1920, physical_h=1080), target_h=710
            )

    def test_validate_step_coords(self) -> None:
        box = compute_letterbox(MonitorGeometry(name="DP-1", physical_w=2560, physical_h=1440))
        valid_steps = (
            RilEvent("click", ("0", "0")),
            RilEvent("click", ("1000", "1000")),
            RilEvent("middle", ("500", "500")),
            RilEvent("drag", ("10", "20", "1000", "1000")),
            RilEvent("scroll", ("-3", "500", "500")),
            RilEvent("scroll", ("-3",)),
            RilEvent("click", ()),
            RilText("hi"),
        )
        for step in valid_steps:
            self.assertIsNone(validate_step_coords(step, box), f"expected valid: {step}")

        invalid_steps = (
            RilEvent("click", ("1001", "500")),
            RilEvent("click", ("500", "1001")),
            RilEvent("right", ("-1", "100")),
            RilEvent("middle", ("1280", "100")),
            RilEvent("drag", ("10", "20", "500", "1100")),
            RilEvent("scroll", ("-3", "100", "1050")),
        )
        for step in invalid_steps:
            err = validate_step_coords(step, box)
            self.assertIsNotNone(err, f"expected error: {step}")
            assert err is not None
            self.assertIn("out of screen bounds", err)
            self.assertIn("0..1000", err)


if __name__ == "__main__":
    unittest.main()
