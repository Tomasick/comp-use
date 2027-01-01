"""Unit tests for the streaming RIL reader and validator."""

from __future__ import annotations

import random
import unittest

from core.ril_keys import is_valid_key, resolve_char
from core.ril_reader import RilReader, validate_step
from core.types import RilBad, RilEvent, RilStep, RilText


def _feed_chunks(chunks: list[str]) -> list[RilStep]:
    reader = RilReader()
    steps: list[RilStep] = []
    for part in chunks:
        steps.extend(reader.feed(part))
    return steps


def _collapse_text(steps: list[RilStep]) -> list[RilStep]:
    out: list[RilStep] = []
    for step in steps:
        if isinstance(step, RilText) and out and isinstance(out[-1], RilText):
            out[-1] = RilText(out[-1].text + step.text)
        else:
            out.append(step)
    return out


class RilReaderTest(unittest.TestCase):
    def test_click_and_typed_text_emit_atomically(self) -> None:
        reader = RilReader()
        self.assertEqual(reader.feed("«click!511,41"), [])
        self.assertEqual(reader.feed("3>ty"), [RilEvent("click", ("511", "413"))])
        self.assertEqual(reader.feed('pe!"ok'), [])
        self.assertEqual(reader.feed('!">done!»'), [RilText("ok!"), RilEvent("done")])

    def test_quoted_escapes_split_across_chunks(self) -> None:
        chunks = [r'«type!"\u0', r"0abx\u00bb", r" > \"", '"»']
        steps = _feed_chunks(chunks)
        text = "".join(s.text for s in steps if isinstance(s, RilText))
        self.assertEqual(text, '«x» > "')

    def test_chunk_boundary_invariance_including_cyrillic(self) -> None:
        programs = [
            '«click!511,413>type!"ok">done!»',
            '«type!"Привет, \\u00abмир\\u00bb! 123">key!super,return»',
            "«drag!0,0,1279,719>scroll!-2,640,310»",
            "«click!81,24,(shift,ctrl,)>right!11,99»",
            "«keydown!super>key!space>keyup!super»",
            '«done!"line 1\\nline 2"»',
            '«fail!"не нашёл кнопку"»',
            "«?»«noop!»",
            "«no bang»",
        ]
        rng = random.Random(42)
        for program in programs:
            expected = _collapse_text(_feed_chunks([program]))
            char_by_char = _collapse_text(_feed_chunks(list(program)))
            self.assertEqual(char_by_char, expected)
            for _ in range(5):
                chunks: list[str] = []
                pos = 0
                while pos < len(program):
                    end = pos + rng.randint(1, 6)
                    chunks.append(program[pos:end])
                    pos = end
                self.assertEqual(_collapse_text(_feed_chunks(chunks)), expected)

    def test_key_helpers(self) -> None:
        self.assertEqual(resolve_char("plus"), "+")
        self.assertIsNone(resolve_char("return"))
        self.assertTrue(is_valid_key("super"))
        self.assertTrue(is_valid_key("return"))
        self.assertTrue(is_valid_key("a"))
        for alias in (
            "arrowleft",
            "arrowright",
            "arrowup",
            "arrowdown",
            "print",
            "printscreen",
            "sysrq",
        ):
            self.assertTrue(is_valid_key(alias), alias)
        self.assertFalse(is_valid_key("not_a_real_key"))

    def test_validate_step_accepts_valid_and_rejects_bad(self) -> None:
        valid: list[RilStep] = [
            RilEvent("click", ("100", "200")),
            RilEvent("click"),
            RilEvent("drag", ("0", "0", "50", "50")),
            RilEvent("scroll", ("-3", "10", "20")),
            RilEvent("key", ("super", "space")),
            RilEvent("keyup"),
            RilEvent("done", ("ok",)),
            RilText("Привет"),
        ]
        for step in valid:
            self.assertIsNone(validate_step(step))

        invalid: list[RilStep] = [
            RilBad("?"),
            RilEvent("unknown", ()),
            RilEvent("click", ("abc", "10")),
            RilEvent("drag", ("0", "0")),
            RilEvent("scroll", ("1", "2")),
            RilEvent("key", ()),
            RilEvent("key", ("boguskey",)),
            RilEvent("key", ("f13",)),
            RilEvent("key", ("fn",)),
            RilEvent("type", ("bare",)),
            RilEvent("click", ("10", "20"), ("space",)),
        ]
        for step in invalid:
            self.assertIsNotNone(validate_step(step))
        self.assertEqual(validate_step(RilEvent("zoom", ("500", "500"))), "there is no event zoom")
        self.assertIsNone(validate_step(RilEvent("note", ("Ozon: 4 290 ₽",))))

    def test_note_suffix_streams_action_immediately(self) -> None:
        from core.ril_program import extract_ending

        reader = RilReader()
        self.assertEqual(reader.feed("«scroll!-5"), [])
        self.assertEqual(reader.feed(";no"), [RilEvent("scroll", ("-5",))])
        self.assertEqual(
            reader.feed('te!"Ozon товар X: 4 290 ₽"»'),
            [RilEvent("note", ("Ozon товар X: 4 290 ₽",))],
        )
        self.assertIsNone(extract_ending('«scroll!-5;note!"fact"»'))

    def test_typed_leak_stripped_with_chunk_invariance(self) -> None:
        program = r"""«type!"bash '/a/b.sh'\"›key!return›noop!›note!"»"""
        expected = [RilText("bash '/a/b.sh'")]
        self.assertEqual(_collapse_text(_feed_chunks([program])), expected)
        self.assertEqual(_collapse_text(_feed_chunks(list(program))), expected)
        rng = random.Random(7)
        for _ in range(5):
            chunks: list[str] = []
            pos = 0
            while pos < len(program):
                end = pos + rng.randint(1, 5)
                chunks.append(program[pos:end])
                pos = end
            self.assertEqual(_collapse_text(_feed_chunks(chunks)), expected)

        garbage_steps = _feed_chunks([r"""«type!"\"›noop!›note!"»"""])
        self.assertEqual(len(garbage_steps), 1)
        self.assertIsInstance(garbage_steps[0], RilBad)
        self.assertIsNotNone(validate_step(garbage_steps[0]))


if __name__ == "__main__":
    unittest.main()
