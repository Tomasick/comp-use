"""Unit tests for streaming RIL program normalization and closing classification."""

from __future__ import annotations

import unittest

from core.ril_program import classify_closing, extract_ending, extract_program


class RilProgramTest(unittest.TestCase):
    def test_streaming_prefix_is_monotonic(self) -> None:
        samples = [
            "«click!100,200»",
            '«type!"Привет, «мир»!">key!return»',
            "「click!10,20」",
            "click!10,20\n",
            '«type!"forgot quote>key!return»',
            "«noop!»",
            "«click!10,20!>done!»",
        ]
        for sample in samples:
            emitted = ""
            for end in range(1, len(sample) + 1):
                cur, closed = extract_program(sample[:end], finished=False, single_event=True)
                self.assertTrue(
                    cur.startswith(emitted),
                    f"prefix broke for {sample[:end]!r}: {emitted!r} -> {cur!r}",
                )
                emitted = cur
                if closed:
                    break

    def test_single_event_cutoff_and_multi_event(self) -> None:
        text = '«click!10,20>type!"hi"»'
        self.assertEqual(
            extract_program(text, finished=True, single_event=True), ("«click!10,20»", True)
        )
        self.assertEqual(
            extract_program(text, finished=True, single_event=False),
            ('«click!10,20>type!"hi"»', True),
        )

    def test_gbnf_fast_path_handles_streaming_and_escapes(self) -> None:
        self.assertEqual(
            extract_program("«click!12,34", finished=False, strict_grammar=True),
            ("«click!12,34", False),
        )
        self.assertEqual(
            extract_program("«click!12,34»trailing", finished=False, strict_grammar=True),
            ("«click!12,34»", True),
        )
        self.assertEqual(
            extract_program(r'«done!"say \"hi\"»"', finished=False, strict_grammar=True),
            (r'«done!"say \"hi\"\u00bb"', False),
        )
        self.assertEqual(
            extract_program(r'«done!"say \"hi\""»', finished=False, strict_grammar=True),
            (r'«done!"say \"hi\""»', True),
        )
        chain = '«key!ctrl,t>type!"youtube.com">key!return;note!"ok"»trailing'
        emitted = ""
        for end in range(1, len(chain) + 1):
            cur, closed = extract_program(
                chain[:end], finished=False, single_event=False, strict_grammar=True
            )
            self.assertTrue(cur.startswith(emitted))
            emitted = cur
            if closed:
                break
        self.assertEqual(emitted, '«key!ctrl,t>type!"youtube.com">key!return;note!"ok"»')

    def test_alternative_brackets_and_bare_event(self) -> None:
        self.assertEqual(extract_program("「click!15,25」", finished=True), ("«click!15,25»", True))
        self.assertEqual(extract_program("click!15,25\n", finished=True), ("«click!15,25»", True))

    def test_russian_guillemets_and_forgotten_quote(self) -> None:
        out, closed = extract_program('«type!"нажми «Ок» сейчас"»', finished=True)
        self.assertTrue(closed)
        self.assertEqual(out, '«type!"нажми \\u00abОк\\u00bb сейчас"»')

        out2, closed2 = extract_program('«type!"hello world»', finished=True)
        self.assertTrue(closed2)
        self.assertEqual(out2, '«type!"hello world"»')

        out3, _ = extract_program('«type!"hello>key!return»', finished=True, single_event=False)
        self.assertEqual(out3, '«type!"hello">key!return»')

    def test_look_events_normalize_to_noop(self) -> None:
        self.assertEqual(extract_program("«pause!»", finished=True), ("«noop!»", True))
        self.assertEqual(extract_program("«wait!»", finished=True), ("«noop!»", True))

    def test_classify_closing_and_extract_ending(self) -> None:
        self.assertEqual(classify_closing(""), "")
        self.assertEqual(classify_closing("«click!1,2»"), "")
        self.assertEqual(classify_closing("Готово, done!"), "done")
        self.assertEqual(classify_closing("I am looking at the page."), "sentence")
        self.assertEqual(classify_closing("click!10,20"), "")

        self.assertEqual(extract_ending('«done!"готово"»'), ("done", "готово"))
        self.assertEqual(extract_ending('«fail!"ошибка"»'), ("fail", "ошибка"))
        self.assertEqual(extract_ending('«answer!"42"»'), ("answer", "42"))
        self.assertIsNone(extract_ending("«click!10,20»"))


if __name__ == "__main__":
    unittest.main()
