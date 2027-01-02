"""Unit tests for CLI sampling/penalty flags and `run.json` telemetry (`src/app/cli_args.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.cli import build_parser, format_startup_config_line, warn_config_mismatches
from app.cli_args import build_harness_config, parse_cli_args
from app.config import AppConfig, load_app_config
from app.runlog import make_run_dir, write_run_files
from core.types import DEFAULT_CANVAS_H, DEFAULT_CANVAS_W, HarnessConfig
from engine.ports import SessionResult


class CliArgsTest(unittest.TestCase):
    def test_sampling_and_penalty_defaults_and_overrides(self) -> None:
        parser = build_parser()
        defaults = parser.parse_args(["chat"])
        cfg_def = build_harness_config(defaults)
        self.assertEqual(cfg_def.effort, "low")
        self.assertEqual(cfg_def.reasoning_budget_tokens, AppConfig().reasoning_budget)
        self.assertEqual(cfg_def.language, "en")
        self.assertEqual(cfg_def.click_settle_ms, 160)
        self.assertEqual(cfg_def.temperature, 0.1)
        self.assertEqual(cfg_def.thinking_temperature, 0.6)
        self.assertEqual(cfg_def.frequency_penalty, 0.0)
        self.assertEqual(cfg_def.presence_penalty, 0.0)
        self.assertEqual(cfg_def.repetition_penalty, 1.0)
        self.assertEqual(cfg_def.penalty_last_n, 64)

        custom = parser.parse_args(
            [
                "chat",
                "--temperature",
                "0.4",
                "--thinking-temperature",
                "0.7",
                "--frequency-penalty",
                "0.2",
                "--presence-penalty",
                "0.1",
                "--repetition-penalty",
                "1.05",
                "--penalty-last-n",
                "128",
                "--reasoning-budget",
                "256",
            ]
        )
        cfg = build_harness_config(custom)
        self.assertEqual(
            (
                cfg.temperature,
                cfg.thinking_temperature,
                cfg.frequency_penalty,
                cfg.presence_penalty,
                cfg.repetition_penalty,
                cfg.penalty_last_n,
                cfg.reasoning_budget_tokens,
            ),
            (0.4, 0.7, 0.2, 0.1, 1.05, 128, 256),
        )

    def test_desktop_and_language_cli_overrides(self) -> None:
        parser = build_parser()
        custom = parser.parse_args(
            [
                "chat",
                "--language",
                "ru",
                "--machine",
                "my hyprland",
                "--keybinds-file",
                "custom_binds.toml",
                "--keybinds",
                "key!super,w br",
            ]
        )
        self.assertEqual(build_harness_config(custom).language, "ru")
        self.assertEqual(custom.machine, "my hyprland")
        self.assertEqual(custom.keybinds_file, Path("custom_binds.toml"))
        self.assertEqual(custom.keybinds, "key!super,w br")
        disabled = parser.parse_args(["chat", "--keybinds-file", ""])
        self.assertIsNone(disabled.keybinds_file)

    def test_run_json_records_sampling_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = write_run_files(
                make_run_dir(Path(tmp), "Test"),
                "Test",
                SessionResult("done", "ok", ()),
                monitor_name="DP-1",
                session_id="s1",
                config=HarnessConfig(reasoning_budget_tokens=256),
            )
            data = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(data["effort"], "low")
            self.assertEqual(data["reasoning_budget_tokens"], 256)
            self.assertEqual(data["temperature"], 0.1)
            self.assertEqual(data["thinking_temperature"], 0.6)
            self.assertEqual(data["frequency_penalty"], 0.0)
            self.assertEqual(data["presence_penalty"], 0.0)
            self.assertEqual(data["repetition_penalty"], 1.0)
            self.assertEqual(data["penalty_last_n"], 64)

    def test_canvas_config_loading_cli_override_and_validation(self) -> None:
        parser = build_parser()
        cfg_def = build_harness_config(parser.parse_args(["chat"]))
        self.assertEqual((cfg_def.canvas_w, cfg_def.canvas_h), (DEFAULT_CANVAS_W, DEFAULT_CANVAS_H))
        cfg_cli = build_harness_config(
            parser.parse_args(["chat", "--canvas-w", "1344", "--canvas-h", "768"])
        )
        self.assertEqual((cfg_cli.canvas_w, cfg_cli.canvas_h), (1344, 768))
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "config.toml"
            good.write_text("[session]\ncanvas_w = 1344\ncanvas_h = 768\n", encoding="utf-8")
            loaded = load_app_config(good)
            self.assertEqual((loaded.canvas_w, loaded.canvas_h), (1344, 768))
            bad = Path(tmp) / "bad.toml"
            bad.write_text("[session]\ncanvas_w = 1000\ncanvas_h = 768\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad)

    def test_startup_config_line_source_and_warnings(self) -> None:
        args = parse_cli_args(["chat"])
        self.assertTrue(getattr(args, "config_source", ""))
        cfg = HarnessConfig(effort="high", reasoning_budget_tokens=72, thinking_temperature=0.0)
        line = format_startup_config_line(cfg, "cfg/config.toml + cfg/config.local.toml")
        for token in (
            "source=config.toml + config.local.toml",
            "effort=high",
            "budget=72",
            "think_temp=0.0",
            "chains=4",
        ):
            self.assertIn(token, line)
        warn = warn_config_mismatches(cfg)
        self.assertIsNotNone(warn)
        assert warn is not None
        self.assertIn("truncate <think>", warn)
        self.assertIn("thinking_temperature=0.0", warn)
        ok_cfg = HarnessConfig(effort="low", reasoning_budget_tokens=128, thinking_temperature=0.6)
        self.assertIsNone(warn_config_mismatches(ok_cfg))

    def test_chain_steps_config_validation_and_cli_flags(self) -> None:
        parser = build_parser()
        cfg_def = build_harness_config(parser.parse_args(["chat"]))
        self.assertEqual(cfg_def.effective_max_chain_steps, 4)
        cfg_single = build_harness_config(parser.parse_args(["chat", "--single-event"]))
        self.assertEqual(cfg_single.effective_max_chain_steps, 1)
        cfg_custom = build_harness_config(parser.parse_args(["chat", "--max-chain-steps", "3"]))
        self.assertEqual(cfg_custom.effective_max_chain_steps, 3)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_chain.toml"
            bad.write_text("[session]\nmax_chain_steps = 7\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad)


if __name__ == "__main__":
    unittest.main()
