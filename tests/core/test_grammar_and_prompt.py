"""Unit tests for the Basalt GBNF grammar and Qwen4 system prompt builder."""

from __future__ import annotations

import re
import unittest

from core.coords import compute_letterbox
from core.grammar import PLAIN_CHAR_CLASS, RIL_GBNF, build_grammar
from core.prompt import (
    DEFAULT_HYPRLAND_MACHINE,
    DEFAULT_WINDOWS_MACHINE,
    WINDOWS_PROFILE,
    build_chain_system_prompt,
    build_machine_description,
    build_system_prompt,
)
from core.ril_reader import RilReader, validate_step
from core.types import MonitorGeometry


class GrammarAndPromptTest(unittest.TestCase):
    def test_grammar_toggle_and_utf8_support(self) -> None:
        self.assertIsNone(build_grammar(enabled=False))
        grammar = build_grammar(enabled=True)
        self.assertEqual(grammar, RIL_GBNF)
        assert grammar is not None
        self.assertIn('root ::= "«" (action note? | end | "answer!" string) "»"', grammar)
        self.assertIn('note ::= ";note!" string', grammar)
        for line in grammar.splitlines():
            lhs = line.split("::=", 1)[0].strip()
            self.assertRegex(lhs, r"^[a-z][a-z0-9-]*$", f"invalid GBNF rule name: {lhs!r}")
        self.assertIn(PLAIN_CHAR_CLASS, grammar)
        self.assertNotIn("a-zA-Z", PLAIN_CHAR_CLASS)
        self.assertEqual(grammar.count("("), grammar.count(")"))
        self.assertIn('"done!"', grammar)
        self.assertIn('"fail!"', grammar)
        self.assertIn('"answer!"', grammar)
        self.assertIn('"noop!"', grammar)
        self.assertNotIn('"zoom!"', grammar)
        self.assertNotIn("zoom ::=", grammar)

    def test_chain_grammar_and_prompt_contract(self) -> None:
        grammar = build_grammar(enabled=True, max_chain_steps=4)
        assert grammar is not None
        for line in grammar.splitlines():
            lhs = line.split("::=", 1)[0].strip()
            self.assertRegex(lhs, r"^[a-z][a-z0-9-]*$", f"invalid GBNF rule name: {lhs!r}")
        self.assertEqual(grammar.count("("), grammar.count(")"))
        self.assertIn("lead-action", grammar)
        self.assertIn("follow-action", grammar)
        self.assertIn("scroll-rel", grammar)
        self.assertEqual(grammar.count('(">" follow-action)?'), 3)
        follow_line = next(
            line for line in grammar.splitlines() if line.startswith("follow-action")
        )
        for forbidden in ("click", "done", "fail", "answer", "noop"):
            self.assertNotIn(forbidden, follow_line)

        box = compute_letterbox(MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080))
        prompt = build_chain_system_prompt(box, max_chain_steps=4)
        self.assertEqual(prompt, build_chain_system_prompt(box, max_chain_steps=4))
        self.assertIn("# Action chains", prompt)
        self.assertIn("Pointer Lock", prompt)
        self.assertIn("move!X,Y", prompt)
        for program in re.findall(r"«[^«»]*![^«»]*»", prompt):
            steps = RilReader().feed(program)
            self.assertTrue(steps, program)
            for step in steps:
                self.assertIsNone(validate_step(step), program)

    def test_prompt_uses_native_qwen4_1000x1000_without_pixel_hints(self) -> None:
        box = compute_letterbox(MonitorGeometry(name="DP-1", physical_w=2560, physical_h=1440))
        prompt = build_system_prompt(box, effort="low")
        self.assertIn("1000x1000", prompt)
        self.assertNotIn("zoom!", prompt)
        for forbidden in ("128,128", "raw pixel", "display resolution"):
            self.assertNotIn(forbidden, prompt)

    def test_prompt_contract(self) -> None:
        """Test builder behaviour, not wording: prompt text is free to evolve."""
        box = compute_letterbox(MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080))
        base = build_system_prompt(box)
        self.assertEqual(base, build_system_prompt(box), "prefix must be stable for KV cache")
        self.assertIn(DEFAULT_HYPRLAND_MACHINE, base)
        self.assertEqual(build_machine_description(), DEFAULT_HYPRLAND_MACHINE)
        self.assertEqual(
            build_machine_description("custom box", "key!super,w browser"),
            "custom box. Keybinds: key!super,w browser",
        )
        self.assertEqual(
            build_machine_description("", "key!super,w browser"),
            f"{DEFAULT_HYPRLAND_MACHINE}. Keybinds: key!super,w browser",
        )
        self.assertEqual(
            build_machine_description(profile=WINDOWS_PROFILE), DEFAULT_WINDOWS_MACHINE
        )
        self.assertIn("Windows", build_machine_description(profile=WINDOWS_PROFILE))
        self.assertIn("test-machine-xyz", build_system_prompt(box, machine="test-machine-xyz"))
        self.assertNotEqual(base, build_system_prompt(box, timing=False))
        self.assertNotEqual(base, build_system_prompt(box, strict_grammar=False))
        thinking = build_system_prompt(box, effort="low")
        self.assertTrue(thinking.startswith(base) and len(thinking) > len(base))
        for dim in ("1920", "1080", "1536", "864", "1280", "720"):
            self.assertNotIn(dim, base, "prompt must not leak pixel geometry")

    def test_prompt_programs_are_valid_ril(self) -> None:
        box = compute_letterbox(MonitorGeometry(name="HDMI-A-1", physical_w=1920, physical_h=1080))
        variants = [
            build_system_prompt(box, timing=t, strict_grammar=g, effort=e)
            for t in (True, False)
            for g in (True, False)
            for e in ("off", "low")
        ]
        programs = {m for text in variants for m in re.findall(r"«[^«»]*![^«»]*»", text)}
        self.assertTrue(programs)
        for program in programs:
            steps = RilReader().feed(program)
            self.assertTrue(steps, program)
            for step in steps:
                self.assertIsNone(validate_step(step), program)


if __name__ == "__main__":
    unittest.main()
