"""Unit tests for Layer 0 HUD v1 protocol, Russian step labels, and streaming extractor."""

from __future__ import annotations

import unittest

from core.coords import check_pointer_ready
from core.hud_protocol import (
    HUD_PROTOCOL_VERSION,
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudStateEvent,
    HudStepEvent,
    HudTaskResultEvent,
    HudVoiceEndEvent,
    HudVoiceLevelEvent,
    HudVoiceStartEvent,
    event_to_dict,
)
from core.types import RilBad, RilEvent, RilText
from engine.hud_format import (
    describe_step,
    extract_message_prefix,
    extract_step_cursor,
    status_label,
)


class HudEventsProtocolTests(unittest.TestCase):
    def test_describe_step_en_and_status_labels(self) -> None:
        self.assertEqual(
            describe_step(RilEvent("click", ("620", "586"))), ("click", "Click (620, 586)")
        )
        self.assertEqual(describe_step(RilEvent("click", ())), ("click", "Click"))
        self.assertEqual(
            describe_step(RilEvent("double", ("10", "20"))), ("double", "Double click (10, 20)")
        )
        self.assertEqual(describe_step(RilEvent("scroll", ("-3",))), ("scroll", "Scrolling down"))
        self.assertEqual(describe_step(RilEvent("scroll", ("4",))), ("scroll", "Scrolling up"))
        self.assertEqual(
            describe_step(RilEvent("key", ("super", "w"))), ("key", "Pressing Super+W")
        )
        self.assertEqual(describe_step(RilBad("oops")), ("bad", "Invalid command"))
        self.assertEqual(status_label("thinking"), "Thinking…")
        self.assertEqual(status_label("listening"), "Listening…")
        self.assertEqual(status_label("stopped"), "Stopped")
        self.assertEqual(status_label("thinking", lang="ru"), "Думаю…")
        self.assertEqual(status_label("listening", lang="ru"), "Слушаю…")
        self.assertEqual(status_label("stopped", lang="ru"), "Остановлено")

    def test_describe_step_covers_all_ril_actions_ru(self) -> None:
        cases = [
            (RilEvent("click", ("620", "586")), ("click", "Кликаю (620, 586)")),
            (RilEvent("double", ("10", "20")), ("double", "Двойной клик (10, 20)")),
            (RilEvent("triple", ()), ("triple", "Тройной клик")),
            (RilEvent("right", ()), ("right", "Правый клик")),
            (RilEvent("middle", ()), ("middle", "Средний клик")),
            (RilEvent("move", ("5", "6")), ("move", "Навожу курсор")),
            (RilEvent("drag", ("1", "2", "3", "4")), ("drag", "Перетаскиваю")),
            (RilEvent("mousedown", ()), ("mousedown", "Зажимаю мышь")),
            (RilEvent("mouseup", ()), ("mouseup", "Отпускаю мышь")),
            (RilEvent("scroll", ("-3",)), ("scroll", "Прокручиваю вниз")),
            (RilEvent("scroll", ("4",)), ("scroll", "Прокручиваю вверх")),
            (RilEvent("key", ("super", "w")), ("key", "Нажимаю Super+W")),
            (RilEvent("keydown", ("ctrl",)), ("keydown", "Удерживаю Ctrl")),
            (RilEvent("keyup", ()), ("keyup", "Отпускаю клавиши")),
            (RilEvent("noop", ()), ("noop", "Жду обновления экрана")),
            (RilEvent("answer", ("hi",)), ("answer", "Отвечаю")),
            (RilEvent("done", ("ok",)), ("done", "Отвечаю")),
            (RilEvent("fail", ("no",)), ("fail", "Не удалось выполнить")),
            (RilEvent("custom", ()), ("custom", "Действие: custom")),
            (RilBad("oops"), ("bad", "Некорректная команда")),
        ]
        for step, expected in cases:
            self.assertEqual(describe_step(step, lang="ru"), expected)

    def test_describe_step_truncates_typed_text_and_collapses_newlines(self) -> None:
        long_text = "очень длинная\nстрока для проверки усечения текста"
        kind, label = describe_step(RilText(long_text), lang="ru")
        self.assertEqual(kind, "type")
        self.assertTrue(label.startswith("Печатаю «"))
        self.assertTrue(label.endswith("…»"))
        self.assertNotIn("\n", label)
        inner = label.removeprefix("Печатаю «").removesuffix("»")
        self.assertLessEqual(len(inner), 33)

        self.assertEqual(
            describe_step(RilEvent("type", ("Привет",)), lang="ru"), ("type", "Печатаю «Привет»")
        )
        self.assertEqual(describe_step(RilEvent("type", ("Hello",))), ("type", "Typing «Hello»"))

    def test_extract_message_prefix_streams_escapes_safely(self) -> None:
        self.assertEqual(extract_message_prefix("«click!10,20»"), (None, ""))
        self.assertEqual(extract_message_prefix('«done!"Привет'), ("done", "Привет"))
        self.assertEqual(
            extract_message_prefix('«done!"Нажал \\"OK\\"\\n\\u00abТест\\u00bb"»'),
            ("done", 'Нажал "OK"\n«Тест»'),
        )
        self.assertEqual(extract_message_prefix('«answer!"Привет\\'), ("answer", "Привет"))
        self.assertEqual(extract_message_prefix('«answer!"Привет\\u00'), ("answer", "Привет"))
        self.assertEqual(
            extract_message_prefix('«fail!"Ошибка\\t1\\r\\n2"»'), ("fail", "Ошибка\t1\r\n2")
        )

    def test_extract_message_prefix_monotonic_chunks(self) -> None:
        full = '«done!"Нажал \\"OK\\"\\n\\u00abТест\\u00bb"»'
        prev = ""
        for idx in range(1, len(full) + 1):
            kind, text = extract_message_prefix(full[:idx])
            if text:
                self.assertEqual(kind, "done")
                self.assertTrue(text.startswith(prev))
                prev = text
        self.assertEqual(prev, 'Нажал "OK"\n«Тест»')

    def test_event_to_dict_sets_protocol_version_and_types(self) -> None:
        cases = [
            (HudStateEvent("acting", "Кликаю", 2, "task"), "state"),
            (HudVoiceStartEvent(), "voice_start"),
            (HudVoiceEndEvent(), "voice_end"),
            (HudVoiceLevelEvent(0.4, 0.9), "voice_level"),
            (HudStepEvent(2, "click", "Кликаю (1, 2)", "click!1,2"), "step"),
            (HudLlmDeltaEvent("answer", "Ок", True), "llm_delta"),
            (HudTaskResultEvent("done", "Готово", 3, 88.5), "task_result"),
            (HudSessionResetEvent(), "session_reset"),
        ]
        for event, expected_type in cases:
            payload = event_to_dict(event)
            self.assertEqual(payload["v"], HUD_PROTOCOL_VERSION)
            self.assertEqual(payload["type"], expected_type)

    def test_extract_step_cursor_and_check_pointer_ready(self) -> None:
        self.assertEqual(
            extract_step_cursor(RilEvent("click", ("1200", "-5"))), (1000.0, 0.0, None, None)
        )
        self.assertEqual(
            extract_step_cursor(RilEvent("drag", ("10", "20", "800", "600"))),
            (800.0, 600.0, 10.0, 20.0),
        )
        self.assertEqual(
            extract_step_cursor(RilEvent("scroll", ("-3", "500", "400"))),
            (500.0, 400.0, None, None),
        )
        self.assertEqual(
            extract_step_cursor(RilEvent("click", ()), fallback=(333, 444)),
            (333.0, 444.0, None, None),
        )
        self.assertEqual(extract_step_cursor(RilEvent("click", ())), (None, None, None, None))
        self.assertEqual(extract_step_cursor(RilText("hi")), (None, None, None, None))

        self.assertIsNotNone(check_pointer_ready(RilEvent("click", ()), None))
        self.assertIsNotNone(check_pointer_ready(RilEvent("scroll", ("-3",)), None))
        self.assertIsNone(check_pointer_ready(RilEvent("click", ()), (100, 200)))
        self.assertIsNone(check_pointer_ready(RilEvent("click", ("100", "200")), None))
        self.assertIsNone(check_pointer_ready(RilEvent("scroll", ("-3", "10", "20")), None))

        step_dict = event_to_dict(
            HudStepEvent(2, "drag", "Перетаскиваю", "drag!1,2,3,4", 3.0, 4.0, 1.0, 2.0)
        )
        self.assertEqual(
            (
                step_dict["cursor_x"],
                step_dict["cursor_y"],
                step_dict["from_x"],
                step_dict["from_y"],
            ),
            (3.0, 4.0, 1.0, 2.0),
        )
        scroll_dict = event_to_dict(
            HudStepEvent(2, "scroll", "Прокручиваю", "scroll!-3,50,50", 50.0, 50.0, scroll_dir=-1)
        )
        self.assertEqual(scroll_dict["scroll_dir"], -1)
        plain_dict = event_to_dict(HudStepEvent(2, "noop", "Жду", "noop!"))
        self.assertNotIn("cursor_x", plain_dict)
        self.assertNotIn("scroll_dir", plain_dict)


if __name__ == "__main__":
    unittest.main()
