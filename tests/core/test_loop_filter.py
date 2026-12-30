"""Unit tests for the Layer 0 suffix repetition-loop filter (`src/core/loop_filter.py`)."""

from __future__ import annotations

import unittest

from core.loop_filter import detect_repetition_loop, sanitize_loop_reply
from core.ril_reader import RilReader
from core.types import RilBad, RilText


class LoopFilterTest(unittest.TestCase):
    def test_detects_exact_turn_62_loop_and_sanitizes(self) -> None:
        raw = '«type!"hyprctl clients | grep -i class\\" | sort -u\\"' + ' | head -30\\"' * 10
        found = detect_repetition_loop(raw)
        self.assertIsNotNone(found)
        clean, err = sanitize_loop_reply(raw, finish_reason="length")
        self.assertIsNotNone(err)
        self.assertIn("period=", err or "")
        self.assertNotIn("head -30", clean)
        self.assertTrue(clean.startswith('«type!"hyprctl clients'))
        self.assertTrue(clean.endswith('"»'))
        steps = RilReader().feed(clean)
        self.assertFalse(any(isinstance(s, RilBad) for s in steps))
        self.assertTrue(any(isinstance(s, RilText) and "hyprctl" in s.text for s in steps))

    def test_detects_closed_loop_reply(self) -> None:
        closed = '«type!"hyprctl clients | grep -i class\\"' + ' | head -20\\"' * 10 + '"»'
        clean, err = sanitize_loop_reply(closed, finish_reason="length")
        self.assertIsNotNone(err)
        self.assertNotIn("head -20", clean)
        steps = RilReader().feed(clean)
        self.assertFalse(any(isinstance(s, RilBad) for s in steps))

    def test_detects_drifting_counter_loop(self) -> None:
        drifting = '«type!"cmd' + "".join(f' | head -{20 + i}\\"' for i in range(8))
        found = detect_repetition_loop(drifting)
        self.assertIsNotNone(found)
        clean, err = sanitize_loop_reply(drifting)
        self.assertIsNotNone(err)
        self.assertIn("drift=", err or "")
        self.assertNotIn("head -27", clean)

    def test_long_meaningful_text_passes_untouched(self) -> None:
        prose = (
            "Привет! Сегодня мы проверяем работу локального агента под Hyprland и Wayland. "
            "Система использует прямой кольцевой буфер в памяти для захвата кадров, чтобы не "
            "тратить время на сжатие в PNG или base64. После каждого действия мы смотрим на "
            "результат и аккуратно продолжаем выполнение задачи пользователя. "
            "If a user asks to draft a detailed release note or long email, the harness must "
            "never impose an arbitrary character cap on typing. Instead, only genuine periodic "
            "or digit-drifting repetition loops are aborted before they can poison the session "
            "history and hurt subsequent turns in Basalt. "
        )
        long_reply = (
            '«type!"'
            + prose * 1
            + (
                "Отдельно проверим второй абзац с другими формулировками: конфигурация сервера "
                "хранится в файле basalt_config.json, где включены media-cache и prompt-cache. "
                "Для устойчивой работы с русским голосом используется GigaAM-v4 на CPU, поэтому "
                "вся видеопамять остаётся свободной для квантованной модели Qwen4. "
                "Finally, remember that temperature controls randomness after the thinking block, "
                "while thinking_temperature adjusts exploration inside reasoning tokens without "
                "invalidating any cached prompt prefixes across turns. "
                "Если нужно ещё подробнее, можно перечислить параметры: частотный штраф помогает "
                "выйти из повторяющихся шаблонов командной строки, а латинское стоп-слово в "
                "списке barge-in гарантирует мгновенную остановку при любом варианте транскрипции."
            )
            + '"»'
        )
        self.assertGreater(len(long_reply), 1200)
        self.assertIsNone(detect_repetition_loop(long_reply))
        clean, err = sanitize_loop_reply(long_reply, finish_reason="length")
        self.assertEqual((clean, err), (long_reply, None))

    def test_legitimate_markdown_divider_and_code_not_flagged(self) -> None:
        md = '«type!"# Section Title\n' + "-" * 30 + '\nBody text explaining steps."»'
        self.assertIsNone(detect_repetition_loop(md))
        code = (
            '«type!"def compute(a, b):\n'
            "    total = a + b\n"
            "    if total > 10:\n"
            "        return total * 2\n"
            '    return total"»'
        )
        self.assertIsNone(detect_repetition_loop(code))
        numbered = (
            '«type!"'
            + "\n".join(
                f"{i}. {label}"
                for i, label in enumerate(
                    ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"), start=1
                )
            )
            + '"»'
        )
        self.assertIsNone(detect_repetition_loop(numbered))

    def test_odd_trailing_backslash_trimmed_to_valid_ril(self) -> None:
        raw = '«type!"foo\\\\\\' + " | head -30" * 10
        clean, err = sanitize_loop_reply(raw)
        self.assertIsNotNone(err)
        self.assertTrue(clean.endswith('"»'))
        steps = RilReader().feed(clean)
        self.assertFalse(any(isinstance(s, RilBad) for s in steps))


if __name__ == "__main__":
    unittest.main()
