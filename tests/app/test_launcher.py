"""Unit tests for cross-platform launcher CLI parsing (`scripts/launcher.py`)."""

from __future__ import annotations

import unittest
from pathlib import Path

from scripts.launcher import _parse_launcher_args  # pyright: ignore[reportPrivateUsage]


class LauncherArgsTest(unittest.TestCase):
    def test_value_flag_does_not_become_task(self) -> None:
        cfg_path, show_cfg, mode, task, extra = _parse_launcher_args(
            ["--chat", "--monitor", "DISPLAY1"]
        )
        self.assertIsNone(cfg_path)
        self.assertFalse(show_cfg)
        self.assertEqual(mode, "chat")
        self.assertIsNone(task)
        self.assertEqual(extra, ["--monitor", "DISPLAY1"])

    def test_voice_dry_run_flags(self) -> None:
        _, show_cfg, mode, task, extra = _parse_launcher_args(["--voice", "--dry-run"])
        self.assertFalse(show_cfg)
        self.assertEqual(mode, "voice")
        self.assertIsNone(task)
        self.assertEqual(extra, ["--dry-run"])

    def test_config_equals_and_positional_task(self) -> None:
        cfg_path, show_cfg, mode, task, extra = _parse_launcher_args(
            ["--config=custom.toml", "Open Notepad", "--effort", "high"]
        )
        self.assertEqual(cfg_path, Path("custom.toml"))
        self.assertFalse(show_cfg)
        self.assertEqual(mode, "run")
        self.assertEqual(task, "Open Notepad")
        self.assertEqual(extra, ["--effort", "high"])


if __name__ == "__main__":
    unittest.main()
