"""Unit tests for append-only KV-cache and image-cache conversation history."""

from __future__ import annotations

import itertools
import unittest

from engine.history import ConversationHistory
from engine.history_models import COLLAPSED_PLACEHOLDER, HistoryBudget, HistoryTurn


class ConversationHistoryTest(unittest.TestCase):
    def test_append_only_prefix_is_stable_across_turns(self) -> None:
        history = ConversationHistory(
            "SYSTEM", HistoryBudget(max_live_images=10, keep_recent_images=4)
        )
        history.append(HistoryTurn("f0.bmp", "Open terminal", "t=0", "«key!super,return»"))
        prefix_1 = history.build_messages()

        history.append(HistoryTurn("f1.bmp", "", "t=0.2s", "«noop!»"))
        prefix_2 = history.build_messages()
        self.assertEqual(prefix_2[: len(prefix_1)], prefix_1)
        self.assertEqual(history.maybe_compact(), 0)
        self.assertEqual(history.live_image_count(), 2)

    def test_batch_compaction_collapses_oldest_and_keeps_recent(self) -> None:
        budget = HistoryBudget(
            max_context=32768, reserve_tokens=2048, max_live_images=6, keep_recent_images=3
        )
        history = ConversationHistory("SYS", budget)
        for i in range(6):
            history.append(
                HistoryTurn(f"frame_{i}.bmp", "task" if i == 0 else "", f"s{i}", f"«click!{i},{i}»")
            )

        collapsed = history.maybe_compact()
        self.assertEqual(collapsed, 3)
        self.assertEqual(history.live_image_count(), 3)
        self.assertEqual(
            [t.collapsed for t in history.turns], [True, True, True, False, False, False]
        )

        msgs = history.build_messages()
        first_user = msgs[1]["content"]
        self.assertIsInstance(first_user, str)
        self.assertIn(COLLAPSED_PLACEHOLDER, first_user)
        self.assertIn("task", first_user)

    def test_token_budget_evicts_oldest_non_user_turns(self) -> None:
        budget = HistoryBudget(
            max_context=4000, reserve_tokens=500, max_live_images=10, keep_recent_images=2
        )
        history = ConversationHistory("SYS", budget)
        history.append(HistoryTurn("f0.bmp", "remember me", "", "«noop!»", image_tokens=900))
        for i in range(1, 6):
            history.append(HistoryTurn(f"f{i}.bmp", "", "", "x" * 900, image_tokens=900))

        history.maybe_compact()
        self.assertTrue(any(t.user_text == "remember me" for t in history.turns))
        self.assertLess(len(history.turns), 6)

        history.clear()
        self.assertEqual(history.turns, [])
        self.assertEqual(
            history.estimated_tokens(), ConversationHistory("SYS", budget).estimated_tokens()
        )

    def test_budget_rejects_live_images_exceeding_shm_ring(self) -> None:
        with self.assertRaises(ValueError):
            HistoryBudget(max_live_images=96, keep_recent_images=8)

    def test_default_budget_compacts_10_to_2_when_pending_image(self) -> None:
        budget = HistoryBudget()
        self.assertEqual(
            (
                budget.max_context,
                budget.reserve_tokens,
                budget.max_live_images,
                budget.keep_recent_images,
                budget.keep_full_reasoning_turns,
                budget.target_low_tokens,
            ),
            (12288, 2048, 10, 2, 2, 2400),
        )
        history = ConversationHistory("SYS", budget)
        for i in range(10):
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    "task" if i == 0 else "",
                    f"s{i}",
                    f'«click!{i},{i};note!"fact-{i}"»',
                    reasoning=f"draft thought {i}",
                    reasoning_tokens=10,
                    note=f"fact-{i}",
                )
            )
        self.assertEqual(history.maybe_compact(pending_image=True), 8)
        self.assertEqual(history.live_image_count(), 2)
        self.assertTrue(all(t.reasoning == "" for t in history.turns[:-2]))
        self.assertTrue(all(t.reasoning for t in history.turns[-2:]))
        self.assertEqual(history.turns[0].note, "fact-0")

    def test_static_frame_compaction_keeps_two_live_images(self) -> None:
        budget = HistoryBudget()
        history = ConversationHistory("SYS", budget)
        for i in range(10):
            history.append(HistoryTurn(f"frame_{i}.bmp", "", f"s{i}", f"«click!{i},{i}»"))
        self.assertEqual(history.maybe_compact(pending_image=False), 8)
        self.assertEqual(history.live_image_count(), 2)
        self.assertFalse(history.turns[-1].collapsed)

    def test_build_messages_includes_reasoning_content_when_present(self) -> None:
        history = ConversationHistory("SYS")
        history.append(
            HistoryTurn(
                "f0.bmp",
                "Открой чат поддержки",
                "s0",
                "«click!750,102»",
                reasoning="Switch to support chat first.",
                reasoning_tokens=6,
            )
        )
        history.append(HistoryTurn("f1.bmp", "", "s1", "«click!1050,688»"))
        msgs = history.build_messages()
        self.assertEqual(msgs[2]["reasoning_content"], "Switch to support chat first.")
        self.assertNotIn("reasoning_content", msgs[4])

    def test_stage_2_compresses_old_reasoning_and_keeps_tail_verbatim(self) -> None:
        long_r = (
            "The Telegram window is open on the right side showing the chat list. "
            "There are many intermediate details about unrelated folders and messages on screen. "
            "Click the target chat near the top."
        )
        budget = HistoryBudget(
            max_context=12288,
            reserve_tokens=2048,
            max_live_images=10,
            keep_recent_images=0,
            keep_full_reasoning_turns=3,
            target_low_tokens=600,
            max_archive_text_tokens=2200,
        )
        history = ConversationHistory("SYS", budget)
        for i in range(10):
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    "task" if i == 0 else "",
                    f"s{i}",
                    f"«click!{i},{i}»",
                    reasoning=long_r,
                    reasoning_tokens=80,
                )
            )
        collapsed = history.maybe_compact(pending_image=True)
        self.assertEqual(collapsed, 10)
        for t in history.turns[:-3]:
            self.assertEqual(t.reasoning, "")
        for t in history.turns[-3:]:
            self.assertEqual(t.reasoning, long_r)

    def test_pending_image_and_actual_prompt_tokens_trigger_compaction_before_400(self) -> None:
        budget = HistoryBudget()
        history = ConversationHistory("SYS", budget)
        for i in range(9):
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    "Вкладку закрой" if i == 0 else "",
                    "s",
                    "«noop!»",
                )
            )
        history.record_prompt_tokens(10314, "«noop!»")
        collapsed = history.maybe_compact(
            pending_image=True,
            pending_text="Вкладку закрой, а не Гугл Хром.",
            pending_stamp="Taken 1.00 s after your last action.",
        )
        self.assertEqual(collapsed, 7)
        self.assertEqual(history.live_image_count(), 2)
        self.assertLess(history.estimated_tokens() + 970, budget.max_context - 1024)

    def test_long_voice_session_evicts_old_user_turns_when_needed(self) -> None:
        budget = HistoryBudget(
            max_context=12288, reserve_tokens=2048, max_live_images=10, keep_recent_images=0
        )
        history = ConversationHistory("SYS", budget)
        for i in range(40):
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    "Очень длинная голосовая команда пользователя " * 10,
                    "Taken 1.00 s after your last action.",
                    '«done!"Выполнено"»',
                    collapsed=(i < 38),
                )
            )
        self.assertGreater(history.estimated_tokens(), budget.soft_limit)
        history.maybe_compact(pending_image=True, pending_text="Ещё команда", pending_stamp="")
        self.assertLess(len(history.turns), 40)
        self.assertGreater(len(history.pending_distill), 0)
        self.assertGreaterEqual(len(history.turns), budget.keep_full_reasoning_turns)
        self.assertLessEqual(history.estimated_tokens(), budget.soft_limit)

    def test_long_session_avoids_per_turn_compaction_thrashing(self) -> None:
        budget = HistoryBudget(
            max_context=12288, reserve_tokens=2048, max_live_images=10, keep_recent_images=0
        )
        history = ConversationHistory("S" * 4000, budget)
        collapsed_counts: list[int] = []
        prompt_tokens = 1350
        for i in range(80):
            task = "Открой вкладку и найди видео" if i % 4 == 0 else ""
            stamp = "Taken 0.12 s after your last action. The pointer is at 640,360."
            reply = "«click!640,360»"
            reasoning = "Вижу браузер YouTube на экране. Нажимаю нужный элемент для продолжения."
            r_tok = 65
            col = history.maybe_compact(
                pending_image=True,
                pending_text=task,
                pending_stamp=stamp,
                pending_image_tokens=920,
            )
            collapsed_counts.append(col)
            if col > 0:
                prompt_tokens = history.estimated_tokens() + 970
            else:
                prompt_tokens += 970 + r_tok + (25 if task else 0)
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    task,
                    stamp,
                    reply,
                    image_tokens=920,
                    reasoning=reasoning,
                    reasoning_tokens=r_tok,
                )
            )
            history.record_prompt_tokens(prompt_tokens, reply, r_tok)

        zero_ratio = sum(1 for c in collapsed_counts if c == 0) / len(collapsed_counts)
        self.assertGreaterEqual(zero_ratio, 0.75)
        consec_ones = sum(1 for a, b in itertools.pairwise(collapsed_counts) if a == 1 and b == 1)
        self.assertEqual(consec_ones, 0)

    def test_16k_marathon_session_keeps_long_cache_streaks_past_turn_100(self) -> None:
        budget = HistoryBudget(
            max_context=16384, reserve_tokens=2048, max_live_images=12, keep_recent_images=0
        )
        history = ConversationHistory("S" * 4000, budget)
        collapsed_counts: list[int] = []
        prompt_tokens = 1350
        for i in range(180):
            task = "Открой вкладку и найди нужное видео" if i % 4 == 0 else ""
            stamp = "Taken 0.12 s after your last action. The pointer is at 640,360."
            reply = "«click!640,360»"
            reasoning = "Проверяю открытое окно. Продолжаю выполнение команды пользователя."
            r_tok = 70
            col = history.maybe_compact(
                pending_image=True,
                pending_text=task,
                pending_stamp=stamp,
                pending_image_tokens=920,
            )
            collapsed_counts.append(col)
            if col > 0:
                prompt_tokens = history.estimated_tokens() + 970
            else:
                prompt_tokens += 970 + r_tok + (28 if task else 0)
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    task,
                    stamp,
                    reply,
                    image_tokens=920,
                    reasoning=reasoning,
                    reasoning_tokens=r_tok,
                )
            )
            history.record_prompt_tokens(prompt_tokens, reply, r_tok)

        late = collapsed_counts[100:]
        late_compactions = sum(1 for c in late if c > 0)
        self.assertGreater(late_compactions, 0)
        self.assertGreaterEqual(len(late) / late_compactions, 6.0)

    def test_for_context_scales_live_images_safely(self) -> None:
        b12 = HistoryBudget.for_context(12288)
        self.assertEqual((b12.max_live_images, b12.idle_compact_images), (6, 2))
        b16 = HistoryBudget.for_context(16384)
        self.assertEqual(
            (b16.max_live_images, b16.keep_recent_images, b16.idle_compact_images), (10, 1, 3)
        )
        b32 = HistoryBudget.for_context(32768)
        self.assertEqual(b32.max_context, 32768)
        self.assertEqual(b32.max_live_images, 24)
        self.assertEqual(b32.keep_recent_images, 1)
        self.assertEqual(b32.max_thumb_images, 2)
        self.assertEqual(b32.idle_compact_images, 3)
        self.assertEqual(b32.rebake_min_turns, 25)
        self.assertEqual(b32.rebake_min_tasks, 3)
        self.assertEqual(b32.hard_rebake_turns, 50)
        self.assertEqual(b32.target_low_tokens, 5000)
        self.assertEqual(b32.max_archive_text_tokens, 6000)
        self.assertEqual(b32.hot_tail_rebake_tokens, 4500)
        self.assertEqual(b32.max_baked_memory_tokens, 10000)
        self.assertEqual(b32.keep_full_reasoning_turns, 2)
        self.assertLess(b32.max_live_images, 32)
        b64 = HistoryBudget.for_context(65536)
        self.assertEqual((b64.target_low_tokens, b64.max_archive_text_tokens), (5000, 6000))
        self.assertEqual(b64.max_baked_memory_tokens, 18000)

    def test_32k_budget_compacts_at_24_images_while_preserving_long_text(self) -> None:
        history = ConversationHistory("SYS", HistoryBudget.for_context(32768))
        for i in range(24):
            self.assertEqual(history.maybe_compact(pending_image=True, pending_image_tokens=920), 0)
            history.append(
                HistoryTurn(
                    f"frame_{i}.bmp",
                    "длинная команда " * 20,
                    f"s{i}",
                    f"«click!{i},{i}»",
                    image_tokens=920,
                    reasoning="размышление " * 15,
                    reasoning_tokens=150,
                    thumb_path=f"thumb_{i}.bmp",
                )
            )
        self.assertEqual(history.live_image_count(), 24)
        self.assertGreater(history.maybe_compact(pending_image=True, pending_image_tokens=920), 0)
        self.assertEqual(history.live_image_count(), 1)
        self.assertEqual(history.thumb_image_count(), 2)
        self.assertEqual(len(history.turns), 24)
        self.assertTrue(all(t.reasoning == "" for t in history.turns[:-2]))
        self.assertTrue(all(t.reasoning for t in history.turns[-2:]))
        self.assertTrue(history.has_unfolded_reasoning())


if __name__ == "__main__":
    unittest.main()
