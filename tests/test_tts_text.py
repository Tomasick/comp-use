"""CPU unit tests for `src/core/tts_text.py` (chunker & Russian normalizer)."""

from __future__ import annotations

import unittest

from core.tts_text import TtsChunker, int_to_ru, normalize_for_tts


class TtsTextTests(unittest.TestCase):
    def test_int_to_ru(self) -> None:
        self.assertEqual(int_to_ru(0), "ноль")
        self.assertEqual(int_to_ru(1), "один")
        self.assertEqual(int_to_ru(21), "двадцать один")
        self.assertEqual(int_to_ru(105), "сто пять")
        self.assertEqual(int_to_ru(-15), "минус пятнадцать")
        self.assertEqual(int_to_ru(1000), "одна тысяча")
        self.assertEqual(int_to_ru(2027), "две тысячи двадцать семь")
        self.assertEqual(int_to_ru(5000), "пять тысяч")

    def test_normalize_ru_numbers_units_and_tags(self) -> None:
        self.assertEqual(
            normalize_for_tts("Загрузка 42% за 09:05, файл 16 ГБ.", lang="ru"),
            "Загрузка сорок два процента за девять ноль пять, файл шестнадцать гигабайт.",
        )
        self.assertEqual(
            normalize_for_tts("Число `3.5` [laughter] и т.д. [unknown]", lang="ru"),
            "Число три целых пять десятых [laughter] и т.д.",
        )

    def test_normalize_disallows_tags_when_disabled(self) -> None:
        self.assertEqual(
            normalize_for_tts("Привет [laughter] мир!", lang="ru", allow_tags=False),
            "Привет мир!",
        )

    def test_chunker_streams_and_deduplicates_final(self) -> None:
        chunker = TtsChunker(min_chars=12)
        out1 = chunker.feed_delta("Первое предложение готово. ")
        self.assertEqual(out1, ["Первое предложение готово."])
        out2 = chunker.feed_delta("Второе ещё пишется")
        self.assertEqual(out2, [])
        tail = chunker.finish("Первое предложение готово. Второе ещё пишется и готово.")
        self.assertEqual(tail, ["Второе ещё пишется и готово."])

    def test_chunker_does_not_split_decimal_or_abbrev(self) -> None:
        chunker = TtsChunker()
        self.assertEqual(chunker.feed_delta("Версия 3.14 и т.д. "), [])
        self.assertEqual(
            chunker.finish("Версия 3.14 и т.д. уже установлена."),
            ["Версия 3.14 и т.д. уже установлена."],
        )

    def test_chunker_reset_clears_buffer(self) -> None:
        chunker = TtsChunker(min_chars=12)
        self.assertEqual(chunker.feed_delta("Старый хвост"), [])
        self.assertEqual(
            chunker.feed_delta("Новая фраза уже здесь!", reset=True), ["Новая фраза уже здесь!"]
        )
        self.assertEqual(chunker.finish("Новая фраза уже здесь!"), [])

    def test_chunker_avoids_four_word_micro_chunk_on_ellipsis(self) -> None:
        text = (
            "Это видео тридцать четыре минуты... точнее двадцать две минуты — "
            "чистка ушей, массаж ушей и поддувание."
        )
        chunks = TtsChunker().finish(text)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith("..."))
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_chunker_keeps_normal_sentence_with_colon_and_commas_intact(self) -> None:
        sentence = "Это видео: чистка ушей, массаж ушей и поддувание в образе персонажа."
        self.assertEqual(TtsChunker().finish(sentence), [sentence])

    def test_chunker_splits_long_multi_clause_russian_sentence(self) -> None:
        long_text = (
            "Идея в том, чтобы компьютерный агент действовал в реальном времени: "
            "вместо размышления перед каждым кликом модель разделяет медленный думающий модуль "
            "и быстрый модуль действий, который сразу нажимает на кнопки, — так ответы ускоряются "
            "в разы, а качество на задачах с рабочим столом, вебом и мобильными приложениями "
            "даже растёт."
        )
        chunker = TtsChunker()
        chunks = chunker.finish(long_text)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 185, f"chunk too long: {len(chunk)} -> {chunk!r}")
        self.assertEqual(" ".join(chunks).split(), long_text.split())


if __name__ == "__main__":
    unittest.main()
