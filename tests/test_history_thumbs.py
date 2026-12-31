"""Unit tests for 3-tier history image compaction (`full -> thumb -> collapsed`)."""

from __future__ import annotations

import unittest

from engine.history import ConversationHistory
from engine.history_compact import collapse_thumbs_for_budget, downgrade_full_images
from engine.history_models import (
    COLLAPSED_PLACEHOLDER,
    COLLAPSED_TOKENS,
    DEFAULT_IMAGE_TOKENS,
    DEFAULT_THUMB_TOKENS,
    HistoryBudget,
    HistoryTurn,
    estimate_turn_tokens,
    fold_turns_shadow,
    resolve_turn_image,
)


def _turn(idx: int, *, thumb: bool = True) -> HistoryTurn:
    return HistoryTurn(
        image_path=f"shm/frame_{idx:06d}.bmp",
        thumb_path=f"shm/thumb_{idx:06d}.bmp" if thumb else None,
        user_text="step",
        stamp="t",
        reply="«noop!»",
        image_tokens=DEFAULT_IMAGE_TOKENS,
        thumb_tokens=DEFAULT_THUMB_TOKENS,
    )


class HistoryThumbsTests(unittest.TestCase):
    def test_epochal_compaction_downgrades_full_to_thumb_then_collapsed(self) -> None:
        budget = HistoryBudget(
            max_context=32768,
            max_live_images=4,
            keep_recent_images=2,
            max_thumb_images=3,
        )
        history = ConversationHistory("sys", budget=budget)
        for i in range(4):
            history.append(_turn(i))
        changed = history.maybe_compact(pending_image=True)
        self.assertGreater(changed, 0)
        self.assertEqual(history.live_image_count(), 2)
        self.assertEqual(history.thumb_image_count(), 2)
        msgs = history.build_messages()
        self.assertEqual(msgs[1]["content"][0]["image_url"]["url"], "shm/thumb_000000.bmp")
        self.assertEqual(msgs[5]["content"][0]["image_url"]["url"], "shm/frame_000002.bmp")

        # Add 2 more full turns to exceed max_thumb_images on next compaction.
        history.append(_turn(4))
        history.append(_turn(5))
        history.maybe_compact(pending_image=True)
        self.assertEqual(history.live_image_count(), 2)
        self.assertEqual(history.thumb_image_count(), 3)
        self.assertTrue(history.turns[0].collapsed)
        self.assertEqual(history.turns[0].image_tier, "collapsed")
        msgs2 = history.build_messages()
        self.assertIn(COLLAPSED_PLACEHOLDER, msgs2[1]["content"])

    def test_missing_thumb_path_falls_back_to_collapsed(self) -> None:
        turns = [_turn(0, thumb=False), _turn(1, thumb=False)]
        count, saved = downgrade_full_images(turns, keep_recent=1)
        self.assertEqual(count, 1)
        self.assertEqual(saved, DEFAULT_IMAGE_TOKENS - COLLAPSED_TOKENS)
        self.assertTrue(turns[0].collapsed)
        self.assertEqual(turns[0].image_tier, "collapsed")
        self.assertEqual(resolve_turn_image(turns[0]), ("shm/frame_000000.bmp", True))

    def test_token_accounting_and_fold_shadow(self) -> None:
        full = _turn(0)
        thumb = HistoryTurn(
            image_path=full.image_path,
            thumb_path=full.thumb_path,
            user_text=full.user_text,
            stamp=full.stamp,
            reply=full.reply,
            image_tokens=DEFAULT_IMAGE_TOKENS,
            thumb_tokens=DEFAULT_THUMB_TOKENS,
            image_tier="thumb",
        )
        self.assertEqual(
            estimate_turn_tokens(full) - estimate_turn_tokens(thumb),
            DEFAULT_IMAGE_TOKENS - DEFAULT_THUMB_TOKENS,
        )
        folded = fold_turns_shadow([full, thumb])
        self.assertTrue(all(t.collapsed and t.image_tier == "collapsed" for t in folded))

    def test_collapse_thumbs_for_budget_reclaims_oldest_first(self) -> None:
        turns = [
            HistoryTurn(
                image_path=f"/f_{i}.bmp",
                thumb_path=f"/t_{i}.bmp",
                user_text="",
                stamp="",
                reply="«noop!»",
                image_tier="thumb",
            )
            for i in range(4)
        ]
        count, saved = collapse_thumbs_for_budget(turns, excess_tokens=200)
        self.assertEqual(count, 2)
        self.assertEqual(saved, 2 * (DEFAULT_THUMB_TOKENS - COLLAPSED_TOKENS))
        self.assertEqual(
            [t.image_tier for t in turns], ["collapsed", "collapsed", "thumb", "thumb"]
        )
