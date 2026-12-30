"""Unit tests for `config.toml` loading and CLI override precedence (`src/app/config.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.cli_args import build_harness_config, parse_cli_args
from app.config import (
    DEFAULT_CONFIG_PATH,
    format_human_config,
    format_shell_config,
    load_app_config,
)

_CUSTOM_TOML = """
[app]
mode = "chat"
language = "ru"
monitor = "DP-1"
runs_dir = "out/runs"
save_logs = false
show_trace = false

[desktop]
machine = "a custom Hyprland desktop"
keybinds = "key!super,space launcher"

[basalt]
dir = "ext/basalt"
config = "ext/basalt/cfg.json"
url = "http://127.0.0.1:9090"
model = "qwen4-test"
auto_start = false

[model]
effort = "off"
reasoning_budget = 64
use_grammar = false
temperature = 0.15
thinking_temperature = 0.5
frequency_penalty = 0.1
presence_penalty = 0.2
repetition_penalty = 1.05
penalty_last_n = 32

[session]
timeout_s = 120.0
max_turns = 40
double_esc_ms = 500
mouse_override = true

[hud]
enabled = true
auto_launch = true
port = 9100
show_reasoning = true

[stt]
python = "env/bin/python"
script = "env/worker.py"
model_dir = "models/giga"
silence_ms = 600
vad_threshold = 0.65
future_ms = 240
mic_device = "bluez_input"
stop_words = ["halt", "стоп"]
correction_words = ["wait", "нет"]
"""


class AppConfigTest(unittest.TestCase):
    def test_repo_default_config_loads(self) -> None:
        cfg = load_app_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg.mode, "voice")
        self.assertEqual(cfg.language, "en")
        self.assertEqual(cfg.backend, "auto")
        self.assertEqual(cfg.desktop_machine, "")
        self.assertEqual(cfg.desktop_keybinds, "")
        self.assertIsNone(cfg.monitor)
        self.assertEqual(cfg.basalt_url, "http://127.0.0.1:8080")
        self.assertEqual(cfg.basalt_model, "qwen4")
        self.assertTrue(cfg.basalt_auto_start)
        self.assertEqual(cfg.effort, "low")
        self.assertEqual(cfg.reasoning_budget, 512)
        self.assertEqual(cfg.task_tail_warmup_s, 12.0)
        self.assertEqual(cfg.rebake_idle_s, 60.0)
        self.assertTrue(cfg.use_grammar)
        self.assertEqual(cfg.temperature, 0.3)
        self.assertEqual(cfg.thinking_temperature, 0.6)
        self.assertEqual(cfg.hud_port, 8765)
        self.assertFalse(cfg.hud_enabled)
        self.assertTrue(cfg.hud_auto_launch)
        self.assertEqual(cfg.silence_ms, 480)
        self.assertIsNone(cfg.mic_device)
        self.assertEqual(cfg.stt_stop_words, ())
        self.assertEqual(cfg.stt_correction_words, ())
        self.assertFalse(cfg.mouse_override)

    def test_custom_toml_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "custom.toml"
            cfg_file.write_text(_CUSTOM_TOML, encoding="utf-8")
            cfg = load_app_config(cfg_file)
            self.assertEqual((cfg.mode, cfg.monitor, cfg.effort), ("chat", "DP-1", "off"))
            self.assertEqual(cfg.language, "ru")
            self.assertEqual(cfg.desktop_machine, "a custom Hyprland desktop")
            self.assertEqual(cfg.desktop_keybinds, "key!super,space launcher")
            self.assertEqual(cfg.stt_stop_words, ("halt", "стоп"))
            self.assertEqual(cfg.stt_correction_words, ("wait", "нет"))
            self.assertEqual(cfg.runs_dir, root / "out/runs")
            self.assertEqual(cfg.basalt_dir, root / "ext/basalt")
            self.assertEqual(cfg.basalt_config, root / "ext/basalt/cfg.json")
            self.assertEqual(cfg.basalt_url, "http://127.0.0.1:9090")
            self.assertEqual(cfg.basalt_model, "qwen4-test")
            self.assertFalse(cfg.basalt_auto_start)
            self.assertFalse(cfg.use_grammar)
            self.assertTrue(cfg.hud_enabled and cfg.hud_auto_launch and cfg.hud_show_reasoning)
            self.assertEqual(cfg.hud_port, 9100)
            self.assertEqual(cfg.stt_model_dir, root / "models/giga")
            self.assertEqual(cfg.mic_device, "bluez_input")
            self.assertTrue(cfg.mouse_override)

            shell_out = format_shell_config(cfg)
            self.assertIn("mode=chat", shell_out)
            self.assertIn("basalt_auto_start=0", shell_out)
            self.assertIn("hud_enabled=1", shell_out)
            self.assertIn("hud_port=9100", shell_out)
            self.assertIn("comp-use config", format_human_config(cfg, cfg_file))
            self.assertIn("[desktop]", format_human_config(cfg, cfg_file))
            self.assertIn("language=ru", format_human_config(cfg, cfg_file))

    def test_cli_flags_override_toml_both_ways(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "test.toml"
            cfg_file.write_text(
                '[model]\neffort = "high"\nuse_grammar = false\ntemperature = 0.5\n'
                "[hud]\nenabled = true\n",
                encoding="utf-8",
            )
            args = parse_cli_args(["chat", "--config", str(cfg_file)])
            hcfg = build_harness_config(args)
            self.assertEqual(
                (hcfg.effort, hcfg.use_grammar, hcfg.temperature), ("high", False, 0.5)
            )
            self.assertTrue(args.hud)

            over = parse_cli_args(
                [
                    "chat",
                    "--config",
                    str(cfg_file),
                    "--effort",
                    "low",
                    "--grammar",
                    "--temperature",
                    "0.2",
                    "--no-hud",
                    "--mouse-override",
                ]
            )
            ocfg = build_harness_config(over)
            self.assertEqual((ocfg.effort, ocfg.use_grammar, ocfg.temperature), ("low", True, 0.2))
            self.assertFalse(over.hud)
            self.assertTrue(ocfg.mouse_override)

            off = parse_cli_args(["chat", "--config", str(cfg_file), "--no-mouse-override"])
            self.assertFalse(build_harness_config(off).mouse_override)

    def test_invalid_values_and_missing_explicit_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_app_config(Path(tmp) / "nope.toml")
            bad_mode = Path(tmp) / "bad_mode.toml"
            bad_mode.write_text('[app]\nmode = "teleport"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_mode)
            bad_effort = Path(tmp) / "bad_effort.toml"
            bad_effort.write_text('[model]\neffort = "ultra"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_effort)
            bad_lang = Path(tmp) / "bad_lang.toml"
            bad_lang.write_text('[app]\nlanguage = "de"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_lang)
            bad_backend = Path(tmp) / "bad_backend.toml"
            bad_backend.write_text('[platform]\nbackend = "macos"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_backend)


if __name__ == "__main__":
    unittest.main()
