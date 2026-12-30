"""Unit tests for memory rebake race, hard debounce, KV prefix preservation, and hooks."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from core.trace import TurnTrace
from core.types import HarnessConfig
from engine.history import ConversationHistory
from engine.history_models import SCREEN_UNCHANGED_MARKER, HistoryBudget, HistoryTurn
from engine.memory_rebake import IdleMemoryManager
from engine.ports import SessionHooks
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop


class ScriptedInference:
    def __init__(
        self,
        responses: list[tuple[str, str]],
        *,
        delay_s: float = 0.0,
    ) -> None:
        self.session_id = "sess-kv"
        self.responses = list(responses)
        self.delay_s = delay_s
        self.calls: list[tuple[list[dict[str, Any]], BasaltRequestOptions]] = []
        self.in_flight = asyncio.Event()

    def new_session(self) -> str:
        self.session_id = "sess-kv-reset"
        return self.session_id

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        options: BasaltRequestOptions,
        *,
        cancel_event: asyncio.Event | None = None,
        trace: TurnTrace | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[BasaltDelta]:
        del trace, timeout_s
        self.calls.append((messages, options))
        self.in_flight.set()
        reasoning, text = self.responses.pop(0) if self.responses else ("", "R")
        if self.delay_s > 0:
            try:
                if cancel_event is not None:
                    await asyncio.wait_for(cancel_event.wait(), timeout=self.delay_s)
                    return
                await asyncio.sleep(self.delay_s)
            except TimeoutError:
                pass
        if cancel_event is not None and cancel_event.is_set():
            return
        if reasoning:
            yield BasaltDelta(reasoning=reasoning, reasoning_tokens=12)
        yield BasaltDelta(text=text, finished=True, finish_reason="stop", prompt_tokens=1000)


def _make_blender_history() -> ConversationHistory:
    history = ConversationHistory("ZONE 0", HistoryBudget.for_context(65536))
    rows = [
        ("удали куб", "s0", "«key!a»", "", 0),
        ("", SCREEN_UNCHANGED_MARKER, "«key!x»", "", 0),
        ("", SCREEN_UNCHANGED_MARKER, "«key!x»", "", 0),
        ("", SCREEN_UNCHANGED_MARKER, '«type!"cube"»', "", 0),
        ("", SCREEN_UNCHANGED_MARKER, "«click!410,460»", "thought 4", 10),
        ("", "Taken 0.1 s", '«done!"Не вышло"»', "thought 5", 10),
    ]
    for idx, (user, stamp, reply, r_txt, r_tok) in enumerate(rows):
        history.append(
            HistoryTurn(
                f"f{idx}.bmp",
                user,
                stamp,
                reply,
                reasoning=r_txt,
                reasoning_tokens=r_tok,
                timestamp_hhmm="19:41",
            )
        )
    return history


class MemoryKvFixesTest(unittest.IsolatedAsyncioTestCase):
    async def test_vad_toggle_during_active_task_never_starts_rebake(self) -> None:
        desktop = FakeDesktop()
        distill = json.dumps({"ledger_patch": {"active_workspace": "Blender"}, "episodes": []})
        inf = ScriptedInference(
            [("", '«answer!"Готово"»'), (distill, distill), ("", "R")], delay_s=0.06
        )
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low",
            settle_ms=0,
            idle_compaction=True,
            idle_debounce_s=0.0,
            task_tail_warmup_s=0.0,
            rebake_idle_s=0.0,
        )
        session = AgentSession(desktop, inf, config=cfg)
        session.set_hooks(SessionHooks(on_memory_event=events.append))
        session._idle_memory.mark_rebake_needed()

        task = asyncio.create_task(session.run_task("сделай кубик"))
        await asyncio.wait_for(inf.in_flight.wait(), timeout=1.0)
        session.notify_voice_active(True)
        session.notify_voice_active(False)
        session.notify_voice_active(True)
        session.notify_voice_active(False)
        await asyncio.sleep(0.02)
        self.assertEqual(len(inf.calls), 1)
        self.assertEqual(events, [])

        result = await task
        self.assertEqual(result.status, "answer")
        await asyncio.sleep(0.25)
        self.assertIn("rebake_committed", events)
        await session.close()

    async def test_hard_rebake_respects_idle_debounce_and_cancels_on_followup(self) -> None:
        history = ConversationHistory("SYS", HistoryBudget.for_context(65536))
        for i in range(4):
            reply = '«answer!"Готово"»' if i == 3 else '«type!"blender"»'
            history.append(HistoryTurn(f"f{i}.bmp", "задача" if i == 0 else "", "s", reply))
        distill = json.dumps({"ledger_patch": {"active_workspace": "Hyprland"}, "episodes": []})
        inf = ScriptedInference([(distill, distill), ("", "R")])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low",
            idle_compaction=True,
            idle_debounce_s=0.12,
            task_tail_warmup_s=0.5,
            rebake_idle_s=1.0,
        )
        mgr = IdleMemoryManager(history, inf, cfg, on_event=events.append)
        mgr.mark_rebake_needed()
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.03)
        await mgr.cancel_and_wait()
        self.assertEqual(inf.calls, [])
        self.assertEqual(events, [])

        mgr.schedule_after_task("done")
        await asyncio.sleep(0.22)
        self.assertEqual(events, ["rebake_committed"])
        self.assertEqual(len(inf.calls), 2)

    async def test_hard_rebake_keeps_two_folded_turns_and_distills_no_effect(self) -> None:
        history = _make_blender_history()
        distill = json.dumps(
            {
                "ledger_patch": {"unresolved": ["Blender ignored key!a and key!x"]},
                "episodes": [{"ts": "19:41", "status": "fail", "summary": "Keys had no effect."}],
            }
        )
        inf = ScriptedInference([("", distill), ("", "R")])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low",
            idle_compaction=True,
            idle_debounce_s=0.0,
            task_tail_warmup_s=0.0,
            rebake_idle_s=0.0,
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "19:42", on_event=events.append)
        mgr.mark_rebake_needed()
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.05)

        self.assertEqual(events, ["rebake_committed"])
        distill_user = inf.calls[0][0][1]["content"]
        self.assertIn("No-effect actions: key!a, key!x (x2)", distill_user)
        self.assertIn('type!"cube"', distill_user)
        self.assertEqual(len(history.turns), 2)
        self.assertTrue(all(t.collapsed and not t.reasoning for t in history.turns))
        self.assertIn("Blender ignored key!a and key!x", history.system_prompt)

    async def test_back_to_back_tasks_preserve_kv_prefix_with_reasoning(self) -> None:
        desktop = FakeDesktop()
        inf = ScriptedInference(
            [
                ("First reasoning kept for KV cache.", '«done!"Готово"»'),
                ("Second step.", '«done!"Ок"»'),
            ]
        )
        cfg = HarnessConfig(effort="low", settle_ms=0, idle_compaction=False)
        session = AgentSession(desktop, inf, config=cfg)
        await session.run_task("первая задача")
        await session.run_task("вторая задача")

        self.assertEqual(len(inf.calls), 2)
        first_msgs = inf.calls[0][0]
        second_msgs = inf.calls[1][0]
        self.assertEqual(second_msgs[: len(first_msgs)], first_msgs)
        self.assertEqual(
            second_msgs[len(first_msgs)]["reasoning_content"],
            "First reasoning kept for KV cache.",
        )

    async def test_session_reset_clears_pending_rebake_and_emits_hook(self) -> None:
        desktop = FakeDesktop()
        inf = ScriptedInference([("", "R")])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low",
            settle_ms=0,
            idle_compaction=True,
            idle_debounce_s=0.0,
            task_tail_warmup_s=0.0,
            rebake_idle_s=0.0,
        )
        session = AgentSession(desktop, inf, config=cfg)
        session.set_hooks(SessionHooks(on_memory_event=events.append))
        session._idle_memory.mark_rebake_needed()
        session.reset()
        session.notify_voice_active(False)
        await asyncio.sleep(0.05)
        self.assertEqual(inf.calls, [])
        self.assertEqual(events, [])
        await session.close()


if __name__ == "__main__":
    unittest.main()
