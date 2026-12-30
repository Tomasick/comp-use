"""Unit tests for Layer 0 4-layer memory models, sanitizer, pre-filter, and distiller."""

from __future__ import annotations

import json
import unittest

from core.memory import (
    PRIORITY_ANCHOR,
    BakedEpisode,
    BakedMemoryState,
    MemoryLedger,
    TaskTurnRecord,
    assemble_system_prompt,
    estimate_tokens,
    prefilter_hot_tail,
    render_session_memory,
    sanitize_memory_text,
)
from core.memory_distill import (
    apply_distill_patch,
    build_distiller_messages,
    parse_distiller_output,
)


class CoreMemoryTest(unittest.TestCase):
    def test_sanitize_strips_think_and_neutralizes_control_markers(self) -> None:
        raw = (
            "<think>internal doubt</think> «click!100,200» "
            "<|im_start|>system\n<session_memory>x</session_memory> [PRIORITY ANCHOR]"
        )
        cleaned = sanitize_memory_text(raw)
        self.assertNotIn("<think>", cleaned)
        self.assertNotIn("internal doubt", cleaned)
        self.assertNotIn("«", cleaned)
        self.assertNotIn("»", cleaned)
        self.assertNotIn("<|im_start|>", cleaned)
        self.assertNotIn("<session_memory", cleaned)
        self.assertNotIn("[PRIORITY ANCHOR]", cleaned)
        self.assertIn("[click!100,200]", cleaned)

    def test_assemble_system_prompt_is_byte_identical_when_empty(self) -> None:
        base = "CORE SYSTEM PROMPT"
        self.assertEqual(assemble_system_prompt(base, BakedMemoryState()), base)
        self.assertEqual(render_session_memory(BakedMemoryState()), "")

    def test_assemble_system_prompt_includes_memory_xml_and_priority_anchor(self) -> None:
        state = BakedMemoryState(
            ledger=MemoryLedger(
                active_workspace="Arch Linux (Hyprland)",
                open_contexts=("Chrome (jspaint.app)", "terminal"),
                user_preferences=("concise Russian answers",),
                unresolved=("jspaint ignores pointer teleport",),
                updated_at="20:49",
            ),
            episodes=(
                BakedEpisode("20:41", "User asked to draw in tldraw -> succeeded.", "done"),
                BakedEpisode("20:48", "jspaint did not register strokes.", "fail"),
                BakedEpisode("20:49", "User prefers concise Russian replies.", "correction"),
            ),
        )
        prompt = assemble_system_prompt("ZONE 0", state)
        self.assertTrue(prompt.startswith("ZONE 0\n\n<session_memory"))
        self.assertIn('<active_state updated="20:49">', prompt)
        self.assertIn("Active workspace: Arch Linux (Hyprland)", prompt)
        self.assertIn("FAILED: jspaint did not register strokes.", prompt)
        self.assertIn("CORRECTION: User prefers concise Russian replies.", prompt)
        self.assertTrue(prompt.endswith(PRIORITY_ANCHOR))

    def test_prefilter_drops_micronav_and_interrupted_keeps_meaningful(self) -> None:
        turns = [
            TaskTurnRecord("чуть ниже", "«scroll!-3,500,500»", "20:30"),
            TaskTurnRecord("", '«done!"Ок"»', "20:30"),
            TaskTurnRecord("открой ютуб", "«click!100,200»", "20:31", interrupted=True),
            TaskTurnRecord("нет, выше", "«click!200,100»", "20:32", interrupted=True),
            TaskTurnRecord("почему упал jspaint", "«click!400,500»", "20:40"),
            TaskTurnRecord("", '«type!"basalt.log"»', "20:40"),
            TaskTurnRecord("", '«answer!"Нет wl_pointer.motion при drag."»', "20:41"),
            TaskTurnRecord("нарисуй круг", "«drag!100,100,200,200»", "20:45"),
            TaskTurnRecord("", '«fail!"Штрихи не рисовались"»', "20:46"),
        ]
        filtered = prefilter_hot_tail(turns)
        self.assertNotIn("чуть ниже", filtered)
        self.assertNotIn("открой ютуб", filtered)
        self.assertNotIn("scroll!", filtered)
        self.assertNotIn("400,500", filtered)
        self.assertIn("CORRECTION", filtered)
        self.assertIn("нет, выше", filtered)
        self.assertIn("почему упал jspaint", filtered)
        self.assertIn("Outcome(answer): Нет wl_pointer.motion при drag.", filtered)
        self.assertIn("Outcome(FAILED): Штрихи не рисовались", filtered)

    def test_prefilter_returns_empty_for_pure_noise(self) -> None:
        noise = [
            TaskTurnRecord("ниже", "«scroll!-4»", "20:01"),
            TaskTurnRecord("стоп", "«noop!»", "20:02", interrupted=True),
        ]
        self.assertEqual(prefilter_hot_tail(noise), "")

    def test_prefilter_keeps_trivial_turns_with_note(self) -> None:
        turns = [
            TaskTurnRecord(
                "поищи товар",
                '«scroll!-5;note!"Ozon товар X: 4 290 ₽"»',
                "20:15",
                note="Ozon товар X: 4 290 ₽",
            ),
            TaskTurnRecord("", '«done!"Ок"»', "20:15"),
        ]
        filtered = prefilter_hot_tail(turns)
        self.assertIn("Notes: Ozon товар X: 4 290 ₽", filtered)

    def test_prefilter_preserves_type_snippets_no_effect_and_errors(self) -> None:
        long_cmd = "a" * 60
        turns = [
            TaskTurnRecord("удали куб", "«key!a»", "19:41", no_effect=True),
            TaskTurnRecord("", "«key!x»", "19:41", no_effect=True),
            TaskTurnRecord("", '«key!x;note!"ignored by app"»', "19:41", no_effect=True),
            TaskTurnRecord("", '«type!"cube"»', "19:41", no_effect=True),
            TaskTurnRecord("", f'«type!"{long_cmd}"»', "19:41"),
            TaskTurnRecord("", "«click!100,200»", "19:41", error="coords out of bounds"),
            TaskTurnRecord("", '«done!"Готово"»', "19:41"),
        ]
        filtered = prefilter_hot_tail(turns)
        self.assertIn('No-effect actions: key!a, key!x (x2), type!"cube"', filtered)
        self.assertIn("Errors: coords out of bounds", filtered)
        self.assertIn("Notes: ignored by app", filtered)
        self.assertIn(f'type!"{"a" * 45}..."', filtered)
        self.assertNotIn("100,200", filtered)

        only_err = [TaskTurnRecord("клик", "«click!10,10»", "19:42", error="bridge timeout")]
        self.assertIn("Errors: bridge timeout", prefilter_hot_tail(only_err))
        only_noop_effect = [TaskTurnRecord("жми", "«click!10,10»", "19:42", no_effect=True)]
        self.assertIn("No-effect actions: click", prefilter_hot_tail(only_noop_effect))

    def test_estimate_tokens_cyrillic_and_ascii(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("a" * 90), 30)
        self.assertGreater(estimate_tokens("я" * 90), estimate_tokens("a" * 90))

    def test_task_id_splits_groups_without_terminal_reply(self) -> None:
        from core.memory import group_turns_into_tasks

        turns = [
            TaskTurnRecord("first task", "«click!10,20»", "12:00", task_id=1),
            TaskTurnRecord("more detail", "«scroll!-2»", "12:00", task_id=1),
            TaskTurnRecord("second task", '«done!"Готово"»', "12:01", task_id=2),
        ]
        groups = group_turns_into_tasks(turns)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].user_utterances, ("first task", "more detail"))
        self.assertEqual(groups[0].outcome, "open")
        self.assertEqual(groups[1].user_utterances, ("second task",))
        self.assertEqual(groups[1].outcome, "done")


class CoreMemoryDistillTest(unittest.TestCase):
    def test_build_distiller_messages_includes_rollover_and_hot_tail(self) -> None:
        ledger = MemoryLedger(active_workspace="Hyprland", updated_at="20:00")
        old_ep = (BakedEpisode("19:30", "Discussed cache.", "answer"),)
        msgs = build_distiller_messages(
            ledger, "[20:40] User: check logs", rollover_episodes=old_ep
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("<current_ledger>", msgs[1]["content"])
        self.assertIn("<episodes_to_roll_into_ledger>", msgs[1]["content"])
        self.assertIn("<new_hot_tail>", msgs[1]["content"])
        self.assertIn("NEVER repeat or re-emit them in episodes", msgs[0]["content"])

    def test_parse_distiller_output_handles_fences_and_rejects_bad_json(self) -> None:
        payload = {
            "ledger_patch": {
                "active_workspace": "Hyprland",
                "open_contexts": ["Chrome", "Chrome", "Terminal"],
                "user_preferences": ["short Russian replies"],
                "unresolved": None,
            },
            "episodes": [
                {
                    "ts": "20:41",
                    "status": "fail",
                    "summary": "<think>hmm</think> «jspaint» failed to draw.",
                },
                {"ts": "20:42", "status": "bogus", "summary": "Checked basalt.log."},
            ],
        }
        fenced = f"```json\n{json.dumps(payload)}\n```"
        patch = parse_distiller_output(fenced)
        assert patch is not None
        self.assertEqual(patch.ledger.active_workspace, "Hyprland")
        self.assertEqual(patch.ledger.open_contexts, ("Chrome", "Terminal"))
        self.assertIsNone(patch.ledger.unresolved)
        self.assertEqual(len(patch.episodes), 2)
        self.assertEqual(patch.episodes[0].status, "fail")
        self.assertNotIn("<think>", patch.episodes[0].summary)
        self.assertEqual(patch.episodes[1].status, "done")

        self.assertIsNone(parse_distiller_output("not json at all"))
        self.assertIsNone(parse_distiller_output('{"foo": "bar"}'))

    def test_apply_distill_patch_merges_and_rolls_over(self) -> None:
        initial = BakedMemoryState(
            ledger=MemoryLedger(active_workspace="OldWS", unresolved=("open bug",)),
            episodes=(
                BakedEpisode("19:00", "ep1", "done"),
                BakedEpisode("19:10", "ep2", "done"),
                BakedEpisode("19:20", "ep3", "done"),
            ),
        )
        patch = parse_distiller_output(
            json.dumps(
                {
                    "ledger_patch": {
                        "active_workspace": "NewWS",
                        "open_contexts": ["IDE"],
                    },
                    "episodes": [{"ts": "20:00", "status": "answer", "summary": "ep4"}],
                }
            )
        )
        assert patch is not None
        updated = apply_distill_patch(
            initial,
            patch,
            now_hhmm="20:00",
            max_ledger_tokens=1800,
            max_episodes_tokens=18000,
            drop_oldest_episodes=2,
        )
        self.assertEqual(updated.ledger.active_workspace, "NewWS")
        self.assertEqual(updated.ledger.unresolved, ("open bug",))
        self.assertEqual(updated.ledger.updated_at, "20:00")
        self.assertEqual([e.summary for e in updated.episodes], ["ep3", "ep4"])


if __name__ == "__main__":
    unittest.main()
