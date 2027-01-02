"""Unit tests for `core.ril_sanitize` stripping leaked RIL/tool suffixes from `type!`."""

from __future__ import annotations

import unittest

from core.ril_sanitize import decode_ril_string, sanitize_typed_raw_body, sanitize_typed_reply


class RilSanitizeTest(unittest.TestCase):
    def test_strips_real_historical_leaks(self) -> None:
        cmd4 = "bash '/home/user/My Projects/demo-app/download_model.sh'"
        cmd3 = "bash '/home/user/My Projects/demo-app/run_script.sh'"
        chrome = (
            "(google-chrome --new-window 'https://en.wikipedia.org/wiki/Wayland_(protocol)' "
            "|| xdg-open 'https://en.wikipedia.org/wiki/Wayland_(protocol)') &"
        )
        cases = [
            (cmd4 + r"""\"›key!return›noop!›note!""", cmd4),
            (cmd4 + r"""\"›noop!›note!""", cmd4),
            (cmd3 + r"""\" + return + ;note!""", cmd3),
            (cmd3 + r"""\" + ;note!""", cmd3),
            (
                r"""hyprctl clients | grep -i -E \"class|title\"\";note!""",
                r"hyprctl clients | grep -i -E \"class|title\"",
            ),
            (chrome + r"""\";note!""", chrome),
            (
                r"""mkdir -p ~/cua-demo\nPYEOF\"”<tool_call>noop!]<tool_call>key!return>""",
                r"mkdir -p ~/cua-demo\nPYEOF",
            ),
        ]
        for raw, expected in cases:
            clean, stripped = sanitize_typed_raw_body(raw)
            self.assertEqual(clean, expected, raw)
            self.assertIsNotNone(stripped, raw)

    def test_strips_edge_case_leaks(self) -> None:
        cases = [
            (r"""bash '/a/b.sh'\"›key!return\"›noop!›note!""", "bash '/a/b.sh'"),
            (r"""echo C:\\\"›key!return""", r"echo C:\\"),
            (r"""ls -la\"\u00bbkey!return""", "ls -la"),
            (r"""bash '/a/b.sh'\"</think>""", "bash '/a/b.sh'"),
            (r"""bash '/a/b.sh'\"</think>\"""", "bash '/a/b.sh'"),
            ("bash '/a/b.sh'</think>", "bash '/a/b.sh'"),
            ("bash '/a/b.sh'<|im_end|>", "bash '/a/b.sh'"),
            (r"""| 4.8 |\"”>ctrl,s</ctrl,s>… wait, one event.""", "| 4.8 |"),
            (r"""echo ok > ~/demo/sysinfo.py\"""", "echo ok > ~/demo/sysinfo.py"),
            (r"""cat ~/demo/out.md\nEOF\n\"」""", r"cat ~/demo/out.md\nEOF\n"),
            ("cat ~/demo/out.md」", "cat ~/demo/out.md"),
            ("ls -la;note!", "ls -la"),
            ("ls -la›key!return", "ls -la"),
            ("ls -la<tool_call>noop!", "ls -la"),
        ]
        for raw, expected in cases:
            clean, stripped = sanitize_typed_raw_body(raw)
            self.assertEqual(clean, expected, raw)
            self.assertIsNotNone(stripped, raw)

    def test_leaves_clean_commands_and_text_untouched(self) -> None:
        clean_cases = [
            "cat > /tmp/out.txt",
            "mkdir a; cd a",
            r"print(\"OS:\", \"Linux\")",
            r"Набор \"Нежность\"",
            r"24\" monitor",
            r"24\"",
            "「quoted」",
            r"echo hello >> /tmp/log.txt",
        ]
        for raw in clean_cases:
            clean, stripped = sanitize_typed_raw_body(raw)
            self.assertEqual(clean, raw, raw)
            self.assertIsNone(stripped, raw)
        self.assertEqual(sanitize_typed_reply("«click!100,200»"), ("«click!100,200»", None))
        for chain in (
            '«type!"hello">key!return»',
            '«key!ctrl,t>type!"youtube.com">key!return»',
        ):
            self.assertEqual(sanitize_typed_reply(chain), (chain, None))

    def test_sanitize_typed_reply_and_all_garbage_fallback(self) -> None:
        corrupted = r"""«type!"bash '/a/b.sh'\"›key!return›noop!›note!"»"""
        clean, stripped = sanitize_typed_reply(corrupted)
        self.assertEqual(clean, """«type!"bash '/a/b.sh'"»""")
        self.assertIsNotNone(stripped)

        all_garbage = r"""«type!"\"›noop!›note!"»"""
        clean_g, stripped_g = sanitize_typed_reply(all_garbage)
        self.assertEqual(clean_g, "«noop!»")
        self.assertIsNotNone(stripped_g)

    def test_decode_ril_string(self) -> None:
        self.assertEqual(decode_ril_string(r"a\nb\tc\"d\\e\u00ab\u00bb"), 'a\nb\tc"d\\e«»')


if __name__ == "__main__":
    unittest.main()
