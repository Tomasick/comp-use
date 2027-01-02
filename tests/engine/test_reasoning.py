"""Unit tests for reasoning normalization, Cyrillic token estimation, and compression."""

from __future__ import annotations

import unittest

from adapters.basalt import BasaltDelta
from core.types import HarnessConfig
from engine.reasoning import (
    BASALT_WRAP_UP,
    compress_reasoning,
    compute_max_tokens,
    estimate_tokens,
    prepare_turn_reasoning,
    strip_wrap_up,
)
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop, ScriptedInference


class ReasoningHelpersTest(unittest.TestCase):
    def test_strip_wrap_up_variants(self) -> None:
        self.assertEqual(strip_wrap_up("Open chat."), "Open chat.")
        self.assertEqual(strip_wrap_up(f"Open chat.\n\n{BASALT_WRAP_UP}\n"), "Open chat.")
        self.assertEqual(strip_wrap_up(f"  {BASALT_WRAP_UP}  "), "")
        self.assertEqual(strip_wrap_up("   "), "")

    def test_estimate_tokens_cyrillic_is_denser_than_ascii(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        ascii_tok = estimate_tokens("a" * 90)
        cyrillic_tok = estimate_tokens("а" * 90)
        self.assertEqual(ascii_tok, 30)
        self.assertGreater(cyrillic_tok, ascii_tok)

    def test_compress_reasoning_preserves_short_text(self) -> None:
        short = "Open Artyom chat.   Click the input field."
        self.assertEqual(compress_reasoning(short), "Open Artyom chat. Click the input field.")
        self.assertEqual(compress_reasoning("   \n\t  "), "")

    def test_compress_reasoning_keeps_first_and_last_sentence(self) -> None:
        text = (
            "The Telegram window is open on the right half of the screen showing several chats. "
            "I clicked Lena earlier by mistake because of a noisy transcript and opened her chat. "
            "Now the user corrected the recipient to Artyom at the top of the list. "
            "Click Artyom at 750,102."
        )
        compressed = compress_reasoning(text, max_chars=180)
        self.assertLessEqual(len(compressed), 180)
        self.assertIn("Telegram window", compressed)
        self.assertIn("Click Artyom at 750,102.", compressed)
        self.assertIn("…", compressed)

    def test_compress_reasoning_truncates_single_long_sentence(self) -> None:
        text = "word " * 80
        compressed = compress_reasoning(text, max_chars=100)
        self.assertLessEqual(len(compressed), 100)
        self.assertTrue(compressed.endswith("…"))

    def test_compress_reasoning_strips_wrap_up(self) -> None:
        text = (
            "The chat list is visible on the left side with Artyom at the top. "
            "Click the input box near the bottom.\n\n"
            f"{BASALT_WRAP_UP}"
        )
        compressed = compress_reasoning(text, max_chars=180)
        self.assertNotIn(BASALT_WRAP_UP, compressed)
        self.assertIn("Click the input box", compressed)
        self.assertEqual(compress_reasoning(BASALT_WRAP_UP), "")

    def test_prepare_turn_reasoning_drops_wrap_up_to_prevent_poisoning(self) -> None:
        self.assertEqual(prepare_turn_reasoning("", 10), ("", 0))
        self.assertEqual(prepare_turn_reasoning("   \n  ", 25), ("", 0))
        self.assertEqual(
            prepare_turn_reasoning("Click the button.", 42),
            ("Click the button.", 42),
        )
        wrapped = f"Click the button.\n\n{BASALT_WRAP_UP}"
        self.assertEqual(prepare_turn_reasoning(wrapped, 96), ("", 0))
        self.assertEqual(prepare_turn_reasoning(BASALT_WRAP_UP, 96), ("", 0))
        self.assertEqual(prepare_turn_reasoning(f"  {BASALT_WRAP_UP}  ", 96), ("", 0))
        cleaned_no_sse, est_no_sse = prepare_turn_reasoning("Открыть чат.", None)
        self.assertEqual(cleaned_no_sse, "Открыть чат.")
        self.assertEqual(est_no_sse, estimate_tokens("Открыть чат."))

    def test_compute_max_tokens_scales_with_effort_and_budget(self) -> None:
        self.assertEqual(compute_max_tokens("off", 128), 256)
        self.assertEqual(compute_max_tokens("high", 512, suppress_thinking=True), 256)
        self.assertEqual(compute_max_tokens("low", 96), 1024)
        self.assertEqual(compute_max_tokens("low", 128), 1024)
        self.assertEqual(compute_max_tokens("low", 2048), 2304)
        self.assertEqual(compute_max_tokens("low", 0), 1024)
        self.assertEqual(compute_max_tokens("high", 0), 2048)
        self.assertEqual(compute_max_tokens("high", 512), 1024)
        self.assertEqual(compute_max_tokens("high", 2048), 2304)


class SessionReasoningHistoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_history_drops_wrap_up_to_prevent_poisoning(self) -> None:
        d = BasaltDelta
        desktop = FakeDesktop()
        raw_r = f"Open Artyom chat.\n\n{BASALT_WRAP_UP}"
        inference = ScriptedInference(
            [
                [
                    d(
                        reasoning=raw_r,
                        text="«click!750,102»",
                        finished=True,
                        finish_reason="stop",
                        reasoning_tokens=96,
                    )
                ],
                [
                    d(
                        reasoning="Now type message.",
                        text='«done!"ok"»',
                        finished=True,
                        finish_reason="stop",
                        reasoning_tokens=5,
                    )
                ],
                [d(text='«done!"silent"»', finished=True, finish_reason="stop")],
            ]
        )
        session = AgentSession(desktop, inference, config=HarnessConfig(effort="low", settle_ms=0))
        res1 = await session.run_task("Write Artyom")
        self.assertEqual(res1.records[0].reasoning, raw_r)
        self.assertEqual(session.history.turns[0].reasoning, "")
        self.assertEqual(session.history.turns[0].reasoning_tokens, 0)
        self.assertNotIn("reasoning_content", inference.calls[1][2])
        self.assertEqual(session.history.turns[1].reasoning, "Now type message.")
        self.assertEqual(session.history.turns[1].reasoning_tokens, 5)
        await session.run_task("No reasoning turn")
        self.assertEqual(inference.calls[2][4]["reasoning_content"], "Now type message.")
        self.assertNotIn("reasoning_content", inference.calls[2][-1])


if __name__ == "__main__":
    unittest.main()
