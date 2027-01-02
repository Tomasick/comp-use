"""Unit tests for non-image emergency valve, patch caching, and VAD-resilient Level-2 warmup."""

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
from engine.history_models import HistoryBudget, HistoryTurn
from engine.input_guard import BridgeInputGuard
from engine.memory_rebake import IdleMemoryManager
from engine.voice_prime import PrimeDeps, VoiceScreenPrimer
from tests.engine.test_session import FakeDesktop


class _ControlledInference:
    def __init__(self, steps: list[tuple[str, float, asyncio.Event | None]]) -> None:
        self.session_id = "bg-sess"
        self.steps = list(steps)
        self.calls: list[BasaltRequestOptions] = []

    def new_session(self) -> str:
        self.session_id = "bg-sess-new"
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
        del messages, trace, timeout_s
        self.calls.append(options)
        text, delay_s, started = self.steps.pop(0) if self.steps else ("R", 0.0, None)
        if started is not None:
            started.set()
        if delay_s > 0:
            try:
                if cancel_event is not None:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay_s)
                    return
                await asyncio.sleep(delay_s)
            except TimeoutError:
                pass
        if cancel_event is not None and cancel_event.is_set():
            return
        yield BasaltDelta(text=text, finished=True, finish_reason="stop")


def _make_text_backlog(count: int = 5) -> ConversationHistory:
    budget = HistoryBudget(max_context=65536, rebake_min_tokens=100, idle_compact_images=3)
    history = ConversationHistory("ZONE 0", budget)
    for i in range(count):
        history.append(
            HistoryTurn(
                f"f{i}.bmp",
                "открой вкладку" if i == 0 else "",
                "s",
                '«answer!"Готово"»' if i == count - 1 else '«type!"hello"»',
                image_tokens=920,
                collapsed=True,
                timestamp_hhmm="20:10",
            )
        )
    return history


class BackgroundCompactionTest(unittest.IsolatedAsyncioTestCase):
    async def test_emergency_rebake_ignores_live_images_and_triggers_on_text(self) -> None:
        history = ConversationHistory("S" * 16000, HistoryBudget.for_context(32768))
        for i in range(20):
            history.append(
                HistoryTurn(
                    f"f{i}.bmp",
                    "команда" if i == 0 else "",
                    "s",
                    "«click!100,200»",
                    image_tokens=920,
                )
            )
        history.record_prompt_tokens(24500, "«click!100,200»")
        self.assertFalse(history.needs_emergency_rebake())

        # Remove images and push pure text/memory over 70% (22,937) of 32K.
        history.turns = [
            HistoryTurn(f"f{i}.bmp", "текст " * 10, "s", "«noop!»", collapsed=True)
            for i in range(5)
        ]
        history.record_prompt_tokens(23500, "«noop!»")
        self.assertTrue(history.needs_emergency_rebake())

    async def test_emergency_rebake_folds_kept_turns_and_preserves_notes(self) -> None:
        history = _make_text_backlog(4)
        history.turns[-1] = HistoryTurn(
            "f3.bmp", "", "s", "«click!10,20»", image_tokens=920, note="keep-note", collapsed=False
        )
        distill = json.dumps({"ledger_patch": {"active_workspace": "Hyprland"}, "episodes": []})
        inf = _ControlledInference([(distill, 0.0, None), ("R", 0.0, None)])
        cfg = HarnessConfig(effort="low", idle_compaction=True)
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:20")
        self.assertTrue(await mgr.run_emergency_rebake())
        self.assertEqual(history.live_image_count(), 0)
        self.assertTrue(all(t.collapsed for t in history.turns))
        self.assertEqual(history.turns[-1].note, "keep-note")

    async def test_distill_patch_is_reused_when_warmup_is_cancelled(self) -> None:
        history = _make_text_backlog(5)
        distill = json.dumps(
            {
                "ledger_patch": {"active_workspace": "Arch"},
                "episodes": [{"ts": "20:10", "status": "answer", "summary": "Cached patch."}],
            }
        )
        warmup_started = asyncio.Event()
        inf = _ControlledInference(
            [(distill, 0.0, None), ("R", 0.25, warmup_started), ("R", 0.0, None)]
        )
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:11", on_event=events.append)
        mgr.schedule_after_task("answer")
        await asyncio.wait_for(warmup_started.wait(), timeout=1.0)
        await mgr.cancel_and_wait()
        self.assertEqual(len(inf.calls), 2)
        self.assertEqual(history.system_prompt, "ZONE 0")

        # Next cycle skips distiller and only runs the cached warmup.
        mgr.schedule_after_task("answer")
        await asyncio.sleep(0.05)
        self.assertEqual(len(inf.calls), 3)
        self.assertIsNone(inf.calls[2].session_id)
        self.assertEqual(events, ["rebake_committed"])
        self.assertIn("Cached patch.", history.system_prompt)

    async def test_cached_patch_discarded_when_history_version_changes(self) -> None:
        history = _make_text_backlog(5)
        distill_1 = json.dumps(
            {
                "ledger_patch": {"active_workspace": "Old"},
                "episodes": [{"ts": "20:10", "status": "answer", "summary": "Old patch."}],
            }
        )
        distill_2 = json.dumps(
            {
                "ledger_patch": {"active_workspace": "New"},
                "episodes": [{"ts": "20:12", "status": "answer", "summary": "New patch."}],
            }
        )
        warmup_started = asyncio.Event()
        inf = _ControlledInference(
            [
                (distill_1, 0.0, None),
                ("R", 0.25, warmup_started),
                (distill_2, 0.0, None),
                ("R", 0.0, None),
            ]
        )
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.0, rebake_idle_s=0.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, now_hhmm=lambda: "20:12")
        mgr.schedule_after_task("answer")
        await asyncio.wait_for(warmup_started.wait(), timeout=1.0)
        await mgr.cancel_and_wait()
        history.append(HistoryTurn("f_new.bmp", "новый шаг", "s", '«answer!"Ок"»', collapsed=True))

        mgr.schedule_after_task("answer")
        await asyncio.sleep(0.05)
        self.assertEqual(len(inf.calls), 4)
        self.assertEqual(inf.calls[2].session_id, "bg-sess-distill")
        self.assertIn("New patch.", history.system_prompt)

    async def test_vad_blip_preserves_idle_since_timestamp(self) -> None:
        history = ConversationHistory("SYS", HistoryBudget.for_context(32768))
        for i in range(3):
            history.append(HistoryTurn(f"f{i}.bmp", "cmd", "s", "«click!1,2»"))
        now = 100.0
        inf = _ControlledInference([("R", 0.0, None)])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low", idle_compaction=True, task_tail_warmup_s=0.12, rebake_idle_s=1.0
        )
        mgr = IdleMemoryManager(history, inf, cfg, on_event=events.append)
        mgr._clock_s = lambda: now
        mgr.schedule_after_task("done")
        first_idle = mgr._idle_since_s
        await asyncio.sleep(0.06)
        now = 100.06
        mgr.notify_voice_active(True)
        now = 100.08
        mgr.notify_voice_active(False)
        self.assertEqual(mgr._idle_since_s, first_idle)
        await asyncio.sleep(0.08)
        self.assertEqual(events, ["idle_compact_committed"])
        self.assertEqual(history.live_image_count(), 0)

    async def test_inflight_level2_survives_vad_and_primer_waits(self) -> None:
        history = ConversationHistory("SYS", HistoryBudget.for_context(32768))
        for i in range(3):
            history.append(HistoryTurn(f"f{i}.bmp", "cmd", "s", "«click!1,2»"))
        started = asyncio.Event()
        inf = _ControlledInference([("R", 0.08, started), ("R", 0.0, None)])
        events: list[str] = []
        cfg = HarnessConfig(
            effort="low",
            idle_compaction=True,
            voice_prime=True,
            task_tail_warmup_s=0.0,
            rebake_idle_s=1.0,
        )
        mgr = IdleMemoryManager(history, inf, cfg, on_event=events.append)
        desktop = FakeDesktop()
        primer = VoiceScreenPrimer(
            PrimeDeps(
                history, inf, desktop, BridgeInputGuard(desktop), cfg, mgr.wait_level2_warmup
            ),
            on_event=events.append,
        )
        mgr.schedule_after_task("done")
        await asyncio.wait_for(started.wait(), timeout=1.0)
        mgr.notify_voice_active(True)
        primer.on_voice_active(True, task_active=False, need_full=True)
        await asyncio.sleep(0.18)
        self.assertEqual(events[0], "idle_compact_committed")
        self.assertIn("voice_prime_ready", events)
        self.assertEqual(history.live_image_count(), 0)


if __name__ == "__main__":
    unittest.main()
