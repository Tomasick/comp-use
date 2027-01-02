"""Unit tests for OS-aware `keybinds.toml` loading (`src/app/keybinds.py`)."""

from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path

from app.keybinds import (
    DEFAULT_KEYBINDS_PATH,
    load_os_keybinds,
    local_keybinds_path,
    resolve_desktop_keybinds,
)
from core.ril_reader import RilReader, validate_step


class KeybindsTest(unittest.TestCase):
    def test_os_selection_and_common_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "keybinds.toml"
            base.write_text(
                '[common]\n"key!ctrl,t" = "new tab"\n"key!ctrl,w" = "close tab"\n'
                '[windows]\n"key!win,e" = "Explorer"\n"key!ctrl,w" = "close window"\n'
                '[hyprland]\n"key!super,q" = "close window"\n',
                encoding="utf-8",
            )
            win = load_os_keybinds("windows", base)
            self.assertEqual(win, "key!ctrl,t new tab; key!ctrl,w close window; key!win,e Explorer")
            hypr = load_os_keybinds("hyprland", base)
            self.assertEqual(
                hypr, "key!ctrl,t new tab; key!ctrl,w close tab; key!super,q close window"
            )
            other = load_os_keybinds("macos", base)
            self.assertEqual(other, "key!ctrl,t new tab; key!ctrl,w close tab")

    def test_local_override_adds_replaces_and_disables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "keybinds.toml"
            local = root / "keybinds.local.toml"
            self.assertEqual(local_keybinds_path(base), local)
            self.assertEqual(local_keybinds_path(local), local)
            base.write_text(
                '[common]\n"key!ctrl,t" = "new tab"\n"key!ctrl,w" = "close tab"\n'
                '[hyprland]\n"key!super,q" = "close window"\n"key!super,d" = "maximize"\n',
                encoding="utf-8",
            )
            local.write_text(
                '[common]\n"key!ctrl,w" = ""\n'
                '[hyprland]\n"key!super,d" = ""\n'
                '"key!super,q" = "kill active window"\n'
                '"key!super,space" = "launcher"\n',
                encoding="utf-8",
            )
            merged = load_os_keybinds("hyprland", base)
            self.assertEqual(
                merged,
                "key!ctrl,t new tab; key!super,q kill active window; key!super,space launcher",
            )

    def test_resolve_desktop_keybinds_and_missing_files(self) -> None:
        self.assertEqual(
            resolve_desktop_keybinds("hyprland", keybinds_file=None, inline_keybinds="key!a b"),
            "key!a b",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.toml"
            with self.assertRaises(FileNotFoundError):
                resolve_desktop_keybinds("windows", keybinds_file=missing)
            self.assertEqual(
                load_os_keybinds("windows", missing, local_path=root / "none.toml"), ""
            )
            custom = root / "custom.toml"
            custom.write_text('[hyprland]\n"key!super,return" = "terminal"\n', encoding="utf-8")
            self.assertEqual(
                resolve_desktop_keybinds(
                    "hyprland",
                    keybinds_file=custom,
                    inline_keybinds="key!super,w browser",
                ),
                "key!super,return terminal; key!super,w browser",
            )

    def test_invalid_toml_structure_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_table = Path(tmp) / "bad_table.toml"
            bad_table.write_text('common = "not a table"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_os_keybinds("hyprland", bad_table)
            bad_value = Path(tmp) / "bad_value.toml"
            bad_value.write_text('[hyprland]\n"key!super,q" = 123\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_os_keybinds("hyprland", bad_value)

    def test_repo_default_keybinds_file_is_clean_and_valid_ril(self) -> None:
        self.assertTrue(DEFAULT_KEYBINDS_PATH.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            no_local = Path(tmp) / "absent.local.toml"
            win = load_os_keybinds("windows", DEFAULT_KEYBINDS_PATH, local_path=no_local)
            self.assertIn("key!ctrl,t", win)
            self.assertIn("key!win", win)
            self.assertIn("key!alt,f4", win)
            hypr = load_os_keybinds("hyprland", DEFAULT_KEYBINDS_PATH, local_path=no_local)
            self.assertIn("key!ctrl,t", hypr)
            self.assertNotIn("key!super,", hypr)
        data = tomllib.loads(DEFAULT_KEYBINDS_PATH.read_text(encoding="utf-8"))
        for section in data.values():
            if not isinstance(section, dict):
                continue
            for combo in section:
                if ".." in combo:
                    continue
                steps = RilReader().feed(f"«{combo}»")
                self.assertTrue(steps, combo)
                for step in steps:
                    self.assertIsNone(validate_step(step), combo)


if __name__ == "__main__":
    unittest.main()
