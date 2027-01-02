"""Unit tests for `config.toml` loading and CLI override precedence (`src/app/config.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.cli_args import build_harness_config, parse_cli_args
from app.config import (
    DEFAULT_CONFIG_PATH,
    VALID_BACKENDS,
    VALID_EFFORTS,
    VALID_LANGUAGES,
    VALID_MODES,
    describe_config_source,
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
keybinds_file = "binds/custom.toml"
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
        self.assertTrue(DEFAULT_CONFIG_PATH.is_file())
        cfg = load_app_config(DEFAULT_CONFIG_PATH)
        self.assertIn(cfg.mode, VALID_MODES)
        self.assertIn(cfg.language, VALID_LANGUAGES)
        self.assertIn(cfg.backend, VALID_BACKENDS)
        self.assertIn(cfg.effort, VALID_EFFORTS)
        self.assertGreaterEqual(cfg.reasoning_budget, 0)
        self.assertGreaterEqual(cfg.temperature, 0.0)
        self.assertGreater(cfg.hud_port, 0)
        self.assertGreater(cfg.silence_ms, 0)

    def test_local_override_deep_merges_over_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "config.toml"
            local = root / "config.local.toml"
            base.write_text(
                '[app]\nmode = "voice"\n'
                '[basalt]\ndir = "basalt"\nurl = "http://127.0.0.1:8080"\n'
                "[model]\nreasoning_budget = 128\n"
                "[hud]\nenabled = false\nport = 8765\n",
                encoding="utf-8",
            )
            local.write_text(
                '[app]\nmonitor = "DP-1"\n[basalt]\ndir = "ext/basalt"\n[hud]\nenabled = true\n',
                encoding="utf-8",
            )
            with (
                patch("app.config.DEFAULT_CONFIG_PATH", base),
                patch("app.config.LOCAL_CONFIG_PATH", local),
            ):
                merged = load_app_config()
                self.assertEqual(merged.monitor, "DP-1")
                self.assertEqual(merged.basalt_dir, root / "ext/basalt")
                self.assertTrue(merged.hud_enabled)
                self.assertEqual(merged.reasoning_budget, 128)
                self.assertEqual(merged.basalt_url, "http://127.0.0.1:8080")
                self.assertEqual(merged.hud_port, 8765)
                src = describe_config_source()
                self.assertIn(str(base), src)
                self.assertIn(str(local), src)

                explicit = load_app_config(base)
                self.assertIsNone(explicit.monitor)
                self.assertEqual(explicit.basalt_dir, root / "basalt")
                self.assertFalse(explicit.hud_enabled)

    def test_stt_backend_subsections_deep_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "config.toml"
            local = root / "config.local.toml"
            base.write_text(
                '[stt]\nbackend = "tinyasr"\n'
                '[stt.tinyasr]\nlang = "auto"\nlangs = ["ru", "en"]\n'
                "beam = 4\nthreads = 4\neou = true\n"
                '[stt.gigaam]\nmodel_dir = "models/giga-base"\nfuture_ms = 240\n',
                encoding="utf-8",
            )
            local.write_text(
                '[stt.tinyasr]\nlang = "en"\nhotwords = ["Reddit", "Gemini"]\n',
                encoding="utf-8",
            )
            with (
                patch("app.config.DEFAULT_CONFIG_PATH", base),
                patch("app.config.LOCAL_CONFIG_PATH", local),
            ):
                cfg = load_app_config()
                self.assertEqual(cfg.stt_backend, "tinyasr")
                self.assertEqual(cfg.tinyasr.lang, "en")
                self.assertEqual(cfg.tinyasr.langs, ("ru", "en"))
                self.assertEqual(cfg.tinyasr.beam, 4)
                self.assertEqual(cfg.tinyasr.threads, 4)
                self.assertTrue(cfg.tinyasr.eou)
                self.assertEqual(cfg.tinyasr.hotwords, ("Reddit", "Gemini"))
                self.assertEqual(cfg.gigaam.model_dir, root / "models/giga-base")
                self.assertEqual(cfg.gigaam.future_ms, 240)

    def test_custom_toml_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "custom.toml"
            cfg_file.write_text(_CUSTOM_TOML, encoding="utf-8")
            cfg = load_app_config(cfg_file)
            self.assertEqual((cfg.mode, cfg.monitor, cfg.effort), ("chat", "DP-1", "off"))
            self.assertEqual(cfg.language, "ru")
            self.assertEqual(cfg.desktop_machine, "a custom Hyprland desktop")
            self.assertEqual(cfg.desktop_keybinds_file, root / "binds/custom.toml")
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
            self.assertIn("keybinds_file=", format_human_config(cfg, cfg_file))
            self.assertIn("language=ru", format_human_config(cfg, cfg_file))

            empty_kf = root / "no_kf.toml"
            empty_kf.write_text('[desktop]\nkeybinds_file = ""\n', encoding="utf-8")
            self.assertIsNone(load_app_config(empty_kf).desktop_keybinds_file)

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
            bad_stt = Path(tmp) / "bad_stt.toml"
            bad_stt.write_text('[stt]\nbackend = "whisper-nope"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_stt)
            bad_split = Path(tmp) / "bad_split.toml"
            bad_split.write_text('[stt]\nstream_split = "chaos"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_split)
            bad_park = Path(tmp) / "bad_park.toml"
            bad_park.write_text('[session]\ncursor_park = "teleport"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad_park)
            good_park = Path(tmp) / "good_park.toml"
            good_park.write_text('[session]\ncursor_park = "direct"\n', encoding="utf-8")
            self.assertEqual(load_app_config(good_park).cursor_park, "direct")

    def test_semantic_config_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sem_cfg = Path(tmp) / "semantic.toml"
            sem_cfg.write_text(
                '[stt]\nstream_split = "semantic"\n'
                "[stt.semantic]\n"
                "enabled = true\n"
                'model_dir = "custom/sem"\n'
                "threads = 4\n"
                "split_threshold = 0.72\n"
                "route_min_conf = 0.61\n"
                "min_open_words = 3\n"
                "goal_idle_reset_s = 120.0\n",
                encoding="utf-8",
            )
            loaded = load_app_config(sem_cfg)
            self.assertEqual(loaded.stt_stream_split, "semantic")
            self.assertTrue(loaded.semantic.enabled)
            self.assertEqual(loaded.semantic.model_dir, Path(tmp).resolve() / "custom" / "sem")
            self.assertEqual(loaded.semantic.threads, 4)
            self.assertAlmostEqual(loaded.semantic.split_threshold, 0.72)
            self.assertAlmostEqual(loaded.semantic.route_min_conf, 0.61)
            self.assertEqual(loaded.semantic.min_open_words, 3)
            self.assertAlmostEqual(loaded.semantic.goal_idle_reset_s, 120.0)

    def test_min_frame_diff_pct_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok = Path(tmp) / "ok.toml"
            ok.write_text("[session]\nmin_frame_diff_pct = 0.04\n", encoding="utf-8")
            self.assertAlmostEqual(load_app_config(ok).min_frame_diff_pct, 0.04)
            for bad in ("-0.1", "1.5"):
                p = Path(tmp) / f"bad_{bad}.toml"
                p.write_text(f"[session]\nmin_frame_diff_pct = {bad}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_app_config(p)

    def test_dynamic_thinking_config_and_cli_override(self) -> None:
        cfg = load_app_config(DEFAULT_CONFIG_PATH)
        self.assertFalse(cfg.dynamic_thinking)
        self.assertEqual(cfg.effort, "low")
        self.assertEqual(cfg.reasoning_budget, 256)
        self.assertEqual(cfg.capture_format, "cshm")
        self.assertAlmostEqual(cfg.temperature, 0.1)
        self.assertAlmostEqual(cfg.thinking_temperature, 0.6)
        self.assertAlmostEqual(cfg.frequency_penalty, 0.0)
        self.assertAlmostEqual(cfg.repetition_penalty, 1.0)
        self.assertIn("dyn_think=False", format_human_config(cfg, DEFAULT_CONFIG_PATH))
        on = build_harness_config(parse_cli_args(["chat", "--dynamic-thinking"]))
        off = build_harness_config(parse_cli_args(["chat", "--no-dynamic-thinking"]))
        self.assertTrue(on.dynamic_thinking)
        self.assertFalse(off.dynamic_thinking)

    def test_thinking_mode_and_capture_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok = Path(tmp) / "ok.toml"
            ok.write_text(
                '[model]\nthinking_mode = "first_turn_only"\n[session]\ncapture_format = "cshm"\n',
                encoding="utf-8",
            )
            cfg = load_app_config(ok)
            self.assertEqual((cfg.thinking_mode, cfg.capture_format), ("first_turn_only", "cshm"))
            bad = Path(tmp) / "bad.toml"
            bad.write_text('[model]\nthinking_mode = "bogus"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_app_config(bad)
            for rejected in ("bmp", "png"):
                bad_fmt = Path(tmp) / f"bad_fmt_{rejected}.toml"
                bad_fmt.write_text(f'[session]\ncapture_format = "{rejected}"\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_app_config(bad_fmt)
        args = parse_cli_args(["chat", "--thinking-mode", "fast", "--capture-format", "cshm"])
        hcfg = build_harness_config(args)
        self.assertEqual((hcfg.thinking_mode, hcfg.capture_format), ("fast", "cshm"))


if __name__ == "__main__":
    unittest.main()
