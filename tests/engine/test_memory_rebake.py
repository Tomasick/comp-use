"""Unit tests for `IdleMemoryManager` debounce, sanitary rebake, and shadow warmup."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from typing import Any

from adapters.basalt_proto import BasaltDelta, BasaltRequestOptions
from core.memory import PRIORITY_ANCHOR, BakedEpisode, BakedMemoryState, MemoryLedger
from core.trace import TurnTrace
from core.types import HarnessConfig
from engine.history import ConversationHistory
from engine.history_models import HistoryBudget, HistoryTurn
from engine.memory_rebake import IdleMemoryManager
from engine.session import AgentSession
from tests.engine.test_session import FakeDesktop


class RecordingInference:
    def __init__(self, responses: list[str], *, delay_s: float = 0.0) -> None:
        self.session_id = "main-sess"
        self.responses = list(responses)
        self.delay_s = delay_s
        self.calls: list[tuple[list[dict[str, Any]], BasaltRequestOptions]] = []
        self.on_call_started: asyncio.Event | None = None

    def new_session(self) -> str:
        self.session_id = "main-sess-new"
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
        if self.on_call_started is not None:
            self.on_call_started.set()
        text = self.responses.pop(0) if self.responses else "R"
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
        yield BasaltDelta(text=text, finished=True, finish_reason="stop")


def _fill_images(history: ConversationHistory, count: int) -> None:
    for i in range(count):
        history.append(
            HistoryTurn(
                f"frame_{i}.bmp",
                "открой браузер" if i == 0 else "",
                f"s{i}",
                '«done!"ok"»' if i == count - 1 else "«click!100,200»",
                reasoning="thought " * 20,
                reasoning_tokens=40,
                timestamp_hhmm="20:10",
            )
        )


def _make_hot_tail_history() -> ConversationHistory:
    budget = HistoryBudget(
        max_context=65536, max_live_images=10, idle_compact_images=7, rebake_min_tokens=200
    )
    history = ConversationHistory("ZONE 0", budget)
    for i in range(6):
        history.append(
            HistoryTurn(
                f"f{i}.bmp",
                "Найди причину ошибки в логах" if i == 0 else "",
                "s",
                '«answer!"В логах timeout"»' if i == 5 else '«type!"basalt.log"»',
                collapsed=True,
                timestamp_hhmm="20:40",
            )
        )
    return history


class IdleMemoryManagerTest(unittest.IsolatedAsyncioTestCase):
    async def test_debounce_cancel_makes_zero_basalt_calls(self) -> None:
        history = ConversationHistory("BASE SYS", HistoryBudget.for_context(32768))
        _fill_images(history, 7)
        inf = RecordingInference(["R"])
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.2, rebake_idle_s=0.5
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:15")
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.02)
        await mgr.cancel_and_wait()
        self.assertEqual(inf.calls, [])
        self.assertEqual(history.live_image_count(), 7)

    async def test_idle_image_compaction_uses_live_effort_and_commits(self) -> None:
        history = ConversationHistory("BASE SYS", HistoryBudget.for_context(32768))
        _fill_images(history, 7)
        inf = RecordingInference(["R"])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:15", on_event=events.append)
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.05)
        self.assertEqual(events, ["idle_compact_committed"])
        self.assertEqual(len(inf.calls), 1)
        msgs, opts = inf.calls[0]
        self.assertEqual(opts.effort, "low")
        self.assertEqual(opts.max_tokens, 1)
        self.assertIsNone(opts.session_id)
        self.assertEqual(msgs[-1], {"role": "user", "content": "Ready."})
        self.assertEqual(history.live_image_count(), 0)
        self.assertTrue(all(t.collapsed and not t.reasoning for t in history.turns))

    async def test_full_sanitary_rebake_pipeline_commits_memory_and_clears_hot_tail(self) -> None:
        history = _make_hot_tail_history()
        distill_json = json.dumps(
            {
                "ledger_patch": {"active_workspace": "Hyprland", "open_contexts": ["terminal"]},
                "episodes": [
                    {"ts": "20:40", "status": "answer", "summary": "Found timeout in basalt.log."}
                ],
            }
        )
        inf = RecordingInference([distill_json, "R"])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:41", on_event=events.append)
        mgr.schedule_after_task("answer")
        await asyncio.sleep(0.05)

        self.assertEqual(events, ["rebake_committed"])
        self.assertEqual(len(inf.calls), 2)
        _d_msgs, d_opts = inf.calls[0]
        self.assertEqual((d_opts.effort, d_opts.temperature, d_opts.max_tokens), ("off", 0.0, 2048))
        self.assertEqual(d_opts.session_id, "main-sess-distill")
        w_msgs, w_opts = inf.calls[1]
        self.assertEqual((w_opts.effort, w_opts.max_tokens), ("low", 1))
        self.assertIsNone(w_opts.session_id)
        self.assertIn("<session_memory", w_msgs[0]["content"])
        self.assertIn(PRIORITY_ANCHOR, w_msgs[0]["content"])
        self.assertEqual(history.turns, [])
        self.assertIn("Found timeout in basalt.log.", history.system_prompt)

    async def test_noise_only_hot_tail_skips_distiller(self) -> None:
        budget = HistoryBudget(max_context=65536, rebake_min_tokens=20)
        history = ConversationHistory("ZONE 0", budget)
        history.append(HistoryTurn("f0.bmp", "ниже", "s", "«scroll!-5»", collapsed=True))
        history.append(HistoryTurn("f1.bmp", "", "s", '«done!"Ок"»', collapsed=True))
        inf = RecordingInference(["R"])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, on_event=events.append)
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.05)
        self.assertEqual(events, ["rebake_noise_cleared"])
        self.assertEqual(len(inf.calls), 1)
        self.assertEqual(inf.calls[0][1].effort, "low")
        self.assertEqual(history.turns, [])

    async def test_interrupt_during_warmup_preserves_old_system_and_turns(self) -> None:
        budget = HistoryBudget(max_context=65536, rebake_min_tokens=20)
        history = ConversationHistory("ZONE 0", budget)
        history.append(
            HistoryTurn(
                "f0.bmp",
                "открой терминал",
                "s",
                '«answer!"Готово"»',
                collapsed=True,
                timestamp_hhmm="20:10",
            )
        )
        distill_json = json.dumps(
            {
                "ledger_patch": {"active_workspace": "Hyprland"},
                "episodes": [{"ts": "20:10", "status": "answer", "summary": "Opened terminal."}],
            }
        )
        inf = RecordingInference([distill_json, "R"], delay_s=0.2)
        inf.on_call_started = asyncio.Event()
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg)
        mgr.schedule_after_task("answer")
        await asyncio.wait_for(inf.on_call_started.wait(), timeout=1.0)
        await mgr.cancel_and_wait()
        self.assertEqual(history.system_prompt, "ZONE 0")
        self.assertEqual(len(history.turns), 1)

    async def test_bad_distiller_json_backs_off_and_falls_back_to_compact(self) -> None:
        budget = HistoryBudget(
            max_context=65536,
            max_live_images=10,
            idle_compact_images=7,
            rebake_min_tokens=50,
        )
        history = ConversationHistory("ZONE 0", budget)
        _fill_images(history, 7)
        inf = RecordingInference(["not valid json", "R"])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, on_event=events.append)
        mgr.mark_rebake_needed()
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.05)
        self.assertEqual(events, ["rebake_parse_failed", "idle_compact_committed"])
        self.assertEqual(history.live_image_count(), 0)
        self.assertEqual(history.baked_memory, BakedMemoryState())

    async def test_epoch_rollover_compresses_old_half_of_baked_episodes(self) -> None:
        budget = HistoryBudget(
            max_context=65536,
            max_baked_memory_tokens=40,
            rebake_min_tokens=5000,
        )
        history = ConversationHistory("ZONE 0", budget)
        history.baked_memory = BakedMemoryState(
            ledger=MemoryLedger(active_workspace="Arch"),
            episodes=(
                BakedEpisode("19:00", "First old task details " * 5, "done"),
                BakedEpisode("19:10", "Second old task details " * 5, "done"),
                BakedEpisode("19:20", "Recent task three", "done"),
                BakedEpisode("19:30", "Recent task four", "answer"),
            ),
        )
        distill_json = json.dumps(
            {
                "ledger_patch": {"unresolved": ["follow up on task 1"]},
                "episodes": [],
            }
        )
        inf = RecordingInference([distill_json, "R"])
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:00")
        mgr.schedule_after_task("done")
        await asyncio.sleep(0.05)
        self.assertEqual(
            [e.summary for e in history.baked_memory.episodes],
            ["Recent task three", "Recent task four"],
        )
        self.assertEqual(history.baked_memory.ledger.unresolved, ("follow up on task 1",))

    async def test_vad_blocks_idle_and_emergency_rebake_keeps_recent_notes(self) -> None:
        history = _make_hot_tail_history()
        history.turns[-1] = HistoryTurn(
            "f5.bmp", "", "s", "«scroll!-5»", note="keep-me", collapsed=True
        )
        distill_json = json.dumps(
            {"ledger_patch": {"active_workspace": "Hyprland"}, "episodes": []}
        )
        inf = RecordingInference([distill_json, "R"])
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:50")
        mgr.notify_voice_active(True)
        mgr.schedule_after_task("interrupted")
        await asyncio.sleep(0.03)
        self.assertEqual(inf.calls, [])
        self.assertTrue(await mgr.run_emergency_rebake())
        self.assertEqual(len(history.turns), 2)
        self.assertEqual(history.turns[-1].note, "keep-me")

    async def test_emergency_rebake_respects_cancel_event(self) -> None:
        history = _make_hot_tail_history()
        inf = RecordingInference(
            [json.dumps({"ledger_patch": {"active_workspace": "Hyprland"}, "episodes": []})],
            delay_s=0.3,
        )
        cfg = HarnessConfig(effort="low", idle_compaction=True)
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:51")
        cancel = asyncio.Event()
        task = asyncio.create_task(mgr.run_emergency_rebake(cancel_event=cancel))
        await asyncio.sleep(0.02)
        cancel.set()
        self.assertFalse(await task)
        self.assertEqual(len(history.turns), 6)
        self.assertEqual(history.baked_memory, BakedMemoryState())

    async def test_agent_session_close_and_reset_cancel_idle_work(self) -> None:
        desktop = FakeDesktop()
        inf = RecordingInference(['«done!"ok"»'])
        cfg = HarnessConfig(effort="low", settle_ms=0, idle_compaction=True, idle_debounce_s=0.05)
        session = AgentSession(desktop, inf, config=cfg)
        await session.run_task("test")
        session.reset()
        await session.close()
        self.assertEqual(session.history.turns, [])
        self.assertEqual(session.history.baked_memory, BakedMemoryState())


if __name__ == "__main__":
    unittest.main()
