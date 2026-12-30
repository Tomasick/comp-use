"""Unit tests for `HudStateStore`, `HudServer` (aiohttp WS), and HUD CLI flags."""

from __future__ import annotations

import asyncio
import unittest

import aiohttp

from app.cli import build_parser
from app.hud_server import HudServer
from app.hud_store import HudStateStore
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
)


class HudStateStoreTests(unittest.TestCase):
    def test_voice_start_end_noise_discard_and_mid_task_preservation(self) -> None:
        store = HudStateStore("DP-1")
        out = store.apply(HudVoiceStartEvent())
        self.assertEqual(store.state, "listening")
        self.assertTrue(store.voice_active)
        self.assertEqual(out[0]["type"], "state")

        out = store.apply(HudVoiceEndEvent())
        self.assertEqual(store.state, "idle")
        self.assertFalse(store.voice_active)
        self.assertEqual(out[-1]["type"], "voice_level")
        self.assertEqual(out[-1]["rms"], 0.0)

        store.apply(HudStateEvent("acting", "Кликаю", 2, "task"))
        store.apply(HudVoiceStartEvent())
        self.assertEqual(store.state, "acting")
        self.assertTrue(store.voice_active)
        store.apply(HudVoiceEndEvent())
        self.assertEqual(store.state, "acting")
        self.assertFalse(store.voice_active)

        store.apply(HudTaskResultEvent("done", "Готово", 1, 90.0))
        store.apply(HudVoiceStartEvent())
        self.assertEqual(store.state, "done")
        store.apply(HudVoiceEndEvent())
        self.assertEqual(store.state, "done")

    def test_voice_level_micro_jitter_dedup_and_zero_decay(self) -> None:
        store = HudStateStore("DP-1")
        self.assertEqual(len(store.apply(HudVoiceLevelEvent(0.40, 0.9))), 1)
        self.assertEqual(store.apply(HudVoiceLevelEvent(0.42, 0.9)), [])
        self.assertEqual(len(store.apply(HudVoiceLevelEvent(0.52, 0.9))), 1)
        decay = store.apply(HudVoiceLevelEvent(0.0, 0.0))
        self.assertEqual(len(decay), 1)
        self.assertEqual(decay[0]["rms"], 0.0)

    def test_reasoning_gated_by_show_reasoning_flag(self) -> None:
        hidden = HudStateStore("DP-1", show_reasoning=False)
        self.assertEqual(hidden.apply(HudLlmDeltaEvent("reasoning", "секрет", True)), [])
        self.assertEqual(hidden.snapshot()["reasoning"], "")

        shown = HudStateStore("DP-1", show_reasoning=True)
        msgs = shown.apply(HudLlmDeltaEvent("reasoning", "думаю...", True))
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["channel"], "reasoning")
        self.assertEqual(shown.snapshot()["reasoning"], "думаю...")

    def test_interrupted_superseded_vs_user_abort_and_reset(self) -> None:
        store = HudStateStore("DP-1")
        store.apply(HudStateEvent("acting", "Кликаю", 1, "старая"))
        self.assertEqual(
            store.apply(HudTaskResultEvent("interrupted", "superseded by new voice command", 0)),
            [],
        )
        self.assertEqual(
            store.apply(HudTaskResultEvent("interrupted", "voice correction: нет", 0)),
            [],
        )
        self.assertEqual(store.detail, "Кликаю")

        stop_msgs = store.apply(HudTaskResultEvent("interrupted", "voice stop: стоп", 0))
        self.assertEqual(len(stop_msgs), 1)
        self.assertEqual(stop_msgs[0]["state"], "idle")
        self.assertEqual(stop_msgs[0]["detail"], "Stopped")

        msgs = store.apply(HudTaskResultEvent("interrupted", "double_esc", 0))
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["state"], "idle")
        self.assertEqual(msgs[0]["detail"], "Stopped")

        ru_store = HudStateStore("DP-1", language="ru")
        ru_voice = ru_store.apply(HudVoiceStartEvent())
        self.assertEqual(ru_voice[0]["detail"], "Слушаю…")
        ru_stop = ru_store.apply(HudTaskResultEvent("interrupted", "double_esc", 0))
        self.assertEqual(ru_stop[0]["detail"], "Остановлено")

        store.apply(HudLlmDeltaEvent("answer", "Текст", True))
        self.assertNotIn("voice_partial", store.snapshot())
        reset_msgs = store.apply(HudSessionResetEvent())
        self.assertEqual(reset_msgs[0]["type"], "session_reset")
        snap = store.snapshot()
        self.assertEqual((snap["state"], snap["output_text"]), ("idle", ""))
        self.assertEqual(
            (snap["cursor_x"], snap["cursor_y"], snap["cursor_visible"]), (None, None, False)
        )

    def test_store_tracks_and_clears_virtual_cursor_in_snapshot(self) -> None:
        store = HudStateStore("DP-1")
        store.apply(HudStepEvent(1, "click", "Кликаю (400, 300)", "click!400,300", 400.0, 300.0))
        snap = store.snapshot()
        self.assertEqual(
            (snap["cursor_x"], snap["cursor_y"], snap["cursor_visible"]), (400.0, 300.0, True)
        )
        store.apply(HudTaskResultEvent("interrupted", "double_esc", 0))
        snap = store.snapshot()
        self.assertEqual(
            (snap["cursor_x"], snap["cursor_y"], snap["cursor_visible"]), (None, None, False)
        )
        store.apply(HudStepEvent(2, "move", "Навожу", "move!100,200", 100.0, 200.0))
        self.assertTrue(store.snapshot()["cursor_visible"])
        store.apply(HudStateEvent("thinking", "Думаю…", 0, "новая задача"))
        self.assertFalse(store.snapshot()["cursor_visible"])

        store.apply(HudStepEvent(3, "click", "Кликаю (50, 50)", "click!50,50", 50.0, 50.0))
        self.assertTrue(store.snapshot()["cursor_visible"])
        store.apply(HudTaskResultEvent("done", "Готово", 3, 91.0))
        snap_done = store.snapshot()
        self.assertEqual(
            (snap_done["cursor_x"], snap_done["cursor_y"], snap_done["cursor_visible"]),
            (None, None, False),
        )

    def test_soft_voice_confirm_and_pause_do_not_trigger_takeover_stop(self) -> None:
        store = HudStateStore("DP-1")
        store.apply(HudStateEvent("acting", "Кликаю", 1, "task"))
        for reason in ("voice confirmed: ок", "voice pause: подожди"):
            msgs = store.apply(HudTaskResultEvent("interrupted", reason, 0))
            self.assertEqual(len(msgs), 1)
            self.assertEqual(msgs[0]["state"], "idle")
            self.assertNotEqual(msgs[0]["detail"], "Stopped")

    def test_answer_status_is_done_and_fail_is_error(self) -> None:
        store = HudStateStore("DP-1")
        ans = store.apply(HudTaskResultEvent("answer", "Ответ", 1, 90.0))
        self.assertEqual(store.state, "done")
        self.assertEqual(ans[0]["status"], "answer")
        fail = store.apply(HudTaskResultEvent("fail", "Ошибка", 1, 90.0))
        self.assertEqual(store.state, "error")
        self.assertEqual(fail[0]["status"], "fail")


class HudServerAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_broadcast_health_and_slow_client_nonblocking(self) -> None:
        store = HudStateStore("DP-1", show_reasoning=False)
        server = HudServer(store, host="127.0.0.1", port=0)
        port = await server.start()
        try:
            url = f"http://127.0.0.1:{port}"
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/health") as resp:
                    self.assertEqual(await resp.json(), {"ok": True, "clients": 0})
                async with session.ws_connect(f"{url}/ws") as ws:
                    snap = await ws.receive_json(timeout=2)
                    self.assertEqual(snap["v"], HUD_PROTOCOL_VERSION)
                    self.assertEqual(snap["type"], "snapshot")
                    self.assertEqual(snap["monitor"], "DP-1")

                    server.publish(HudStepEvent(1, "click", "Кликаю (1, 2)", "click!1,2"))
                    step_msg = await ws.receive_json(timeout=2)
                    self.assertEqual(step_msg["type"], "step")
                    self.assertEqual(step_msg["label"], "Кликаю (1, 2)")

                    for i in range(150):
                        server.publish(HudVoiceLevelEvent(round(i / 150.0, 2), 0.8))
                    await asyncio.sleep(0)
                    async with session.get(f"{url}/health") as resp:
                        body = await resp.json()
                        self.assertTrue(body["ok"])
        finally:
            await server.stop()

    async def test_enqueue_evicts_oldest_when_full_of_state_events(self) -> None:
        from app.hud_server import CLIENT_QUEUE_MAX, _enqueue_nonblocking

        q: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(maxsize=CLIENT_QUEUE_MAX)
        for i in range(CLIENT_QUEUE_MAX):
            _enqueue_nonblocking(q, {"type": "state", "seq": i})
        _enqueue_nonblocking(q, {"type": "state", "seq": CLIENT_QUEUE_MAX})
        items = [q.get_nowait() for _ in range(CLIENT_QUEUE_MAX)]
        self.assertEqual(items[0], {"type": "state", "seq": 1})
        self.assertEqual(items[-1], {"type": "state", "seq": CLIENT_QUEUE_MAX})


class HudCliFlagsTests(unittest.TestCase):
    def test_parser_accepts_hud_flags(self) -> None:
        parser = build_parser()
        voice = parser.parse_args(["voice", "--hud", "--hud-port", "9100", "--hud-reasoning"])
        self.assertTrue(voice.hud)
        self.assertEqual(voice.hud_port, 9100)
        self.assertTrue(voice.hud_reasoning)

        chat = parser.parse_args(["chat", "--hud"])
        self.assertTrue(chat.hud)
        self.assertEqual(chat.hud_port, 8765)
        self.assertFalse(chat.hud_reasoning)

        combined = parser.parse_args(
            [
                "voice",
                "--monitor",
                "DP-1",
                "--hud",
                "--effort",
                "low",
                "--reasoning-budget",
                "128",
                "--hud-reasoning",
            ]
        )
        self.assertEqual(combined.monitor, "DP-1")
        self.assertTrue(combined.hud)
        self.assertEqual(combined.effort, "low")
        self.assertEqual(combined.reasoning_budget, 128)
        self.assertTrue(combined.hud_reasoning)


if __name__ == "__main__":
    unittest.main()
