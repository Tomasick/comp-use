"""Unit tests for Layer 3 `src/app/` (CLI parser, run telemetry, voice controller)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from app.cli import build_parser, format_result_summary
from app.dataset import DatasetRecorder
from app.runlog import make_run_dir, slugify, write_run_files
from app.voice import VoiceController
from core.types import HarnessConfig
from engine.ports import SessionResult, TurnDatasetRecord, TurnMetrics


class _FakeVoiceSession:
    def __init__(self) -> None:
        self.interrupts: list[str] = []
        self.resets = 0
        self.tasks: list[str] = []

    def interrupt(self, reason: str = "interrupted") -> None:
        self.interrupts.append(reason)

    def reset(self) -> None:
        self.resets += 1

    def inject_speech(self, text: str) -> None:
        del text

    def drain_queued_speech(self) -> str:
        return ""

    async def run_task(
        self,
        task: str,
        *,
        timeout_s: float = 300.0,
        max_turns: int = 100,
    ) -> SessionResult:
        del timeout_s, max_turns
        self.tasks.append(task)
        return SessionResult("done", f"ran {task}", ())


def _sample_result() -> SessionResult:
    t1 = TurnMetrics(
        turn_id=1,
        frame_changed=True,
        ttft_ms=100.0,
        total_ms=200.0,
        prompt_tokens=1000,
        completion_tokens=4,
        cached_tokens=0,
        finish_reason="stop",
        action_text="«noop!»",
        error=None,
        collapsed_images=0,
    )
    t2 = TurnMetrics(
        turn_id=2,
        frame_changed=True,
        ttft_ms=50.0,
        total_ms=120.0,
        prompt_tokens=2000,
        completion_tokens=5,
        cached_tokens=1500,
        finish_reason="stop",
        action_text='«done!"ok"»',
        error=None,
        collapsed_images=0,
    )
    return SessionResult("done", "ok", (t1, t2))


class AppLayerTest(unittest.IsolatedAsyncioTestCase):
    def test_slugify_and_write_run_files(self) -> None:
        self.assertEqual(slugify("Открой Firefox!"), "открой-firefox")
        result = _sample_result()
        summary_line = format_result_summary(result)
        self.assertIn("cache=1500/3000 (50.0%)", summary_line)
        self.assertIn("avg_ttft=75 ms", summary_line)

        with tempfile.TemporaryDirectory() as tmp:
            out = write_run_files(
                make_run_dir(Path(tmp), "Открой Firefox"),
                "Открой Firefox",
                result,
                monitor_name="DP-1",
                session_id="cua-test",
                config=HarnessConfig(effort="low", temperature=0.3, reasoning_budget_tokens=96),
            )
            data = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(data["cache_hit_pct"], 50.0)
            self.assertEqual(data["avg_ttft_ms"], 75.0)
            self.assertEqual(data["effort"], "low")
            self.assertEqual(data["temperature"], 0.3)
            self.assertEqual(data["reasoning_budget_tokens"], 96)
            turns = (out / "turns.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(turns), 2)

    async def test_voice_controller_handles_barge_reset_and_tasks(self) -> None:
        loop = asyncio.get_running_loop()
        fake = _FakeVoiceSession()
        seen: list[str] = []
        controller = VoiceController(fake, loop, on_result=lambda t, _r: seen.append(t))

        controller.on_barge("стоп")
        controller.on_stream_chunk("Новая сессия.", True)
        controller.on_stream_chunk("Открой терминал", True)
        await asyncio.sleep(0)
        await controller.wait_idle()

        self.assertIn("voice stop: стоп", fake.interrupts)
        self.assertEqual(fake.resets, 1)
        self.assertEqual(fake.tasks, ["Открой терминал"])
        self.assertEqual(seen, ["Открой терминал"])

    async def test_voice_controller_injects_stream_and_interrupts_on_correction(self) -> None:
        gate = asyncio.Event()

        class _StreamingFakeSession(_FakeVoiceSession):
            def __init__(self) -> None:
                super().__init__()
                self.injected: list[str] = []

            def inject_speech(self, text: str) -> None:
                self.injected.append(text)

            async def run_task(
                self, task: str, *, timeout_s: float = 300.0, max_turns: int = 100
            ) -> SessionResult:
                del timeout_s, max_turns
                self.tasks.append(task)
                if task == "Перейди на YouTube":
                    await gate.wait()
                return SessionResult("done", "ok", ())

        loop = asyncio.get_running_loop()
        fake = _StreamingFakeSession()
        controller = VoiceController(fake, loop)

        controller.on_stream_chunk("Перейди на YouTube", False)
        await asyncio.sleep(0)
        controller.on_stream_chunk("в поиске вбей новости", True)
        await asyncio.sleep(0)
        self.assertEqual(fake.injected, ["в поиске вбей новости"])
        self.assertEqual(fake.interrupts, [])

        controller.on_correction("нет")
        controller.on_stream_chunk("Нет, выше", True)
        gate.set()
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertIn("voice correction: нет", fake.interrupts)
        self.assertEqual(fake.tasks, ["Перейди на YouTube", "Нет, выше"])

    async def test_voice_controller_handles_confirm_and_standalone_correction_pause(self) -> None:
        gate = asyncio.Event()

        class _GateSession(_FakeVoiceSession):
            async def run_task(
                self, task: str, *, timeout_s: float = 300.0, max_turns: int = 100
            ) -> SessionResult:
                del timeout_s, max_turns
                self.tasks.append(task)
                if task == "Крути вниз":
                    await gate.wait()
                return SessionResult("done", "ok", ())

        loop = asyncio.get_running_loop()
        fake = _GateSession()
        controller = VoiceController(fake, loop)

        controller.on_stream_chunk("Крути вниз", True)
        await asyncio.sleep(0)
        controller.on_stream_chunk("О, да, вот так вот!", True)
        await asyncio.sleep(0)
        gate.set()
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertEqual(fake.tasks, ["Крути вниз"])
        self.assertTrue(any(r.startswith("voice confirmed:") for r in fake.interrupts))

        controller.on_stream_chunk("Отлично, молодец!", True)
        await asyncio.sleep(0)
        self.assertEqual(fake.tasks, ["Крути вниз"])

        gate.clear()
        controller.on_stream_chunk("Крути вниз", True)
        await asyncio.sleep(0)
        controller.on_stream_chunk("Нет, не туда.", True)
        await asyncio.sleep(0)
        gate.set()
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertTrue(any(r.startswith("voice pause:") for r in fake.interrupts))
        self.assertNotIn("Нет, не туда.", fake.tasks)

        controller.on_stream_chunk("Да, открой его", True)
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertEqual(fake.tasks[-1], "Да, открой его")

    async def test_voice_controller_runs_queued_speech_as_separate_task_after_done(self) -> None:
        class _QueuedFakeSession(_FakeVoiceSession):
            def __init__(self) -> None:
                super().__init__()
                self._queue: list[str] = []

            def inject_speech(self, text: str) -> None:
                self._queue.append(text)

            def drain_queued_speech(self) -> str:
                joined = " ".join(self._queue)
                self._queue.clear()
                return joined

            async def run_task(
                self, task: str, *, timeout_s: float = 300.0, max_turns: int = 100
            ) -> SessionResult:
                del timeout_s, max_turns
                self.tasks.append(task)
                if task == "Найди Лейн":
                    self.inject_speech("закрой попап")
                return SessionResult("done", f"ran {task}", ())

        loop = asyncio.get_running_loop()
        fake = _QueuedFakeSession()
        started: list[str] = []
        finished: list[str] = []
        controller = VoiceController(fake, loop, on_result=lambda t, _r: finished.append(t))
        controller.set_task_start_hook(started.append)

        controller.on_stream_chunk("Найди Лейн", True)
        await asyncio.sleep(0)
        await controller.wait_idle()

        self.assertEqual(started, ["Найди Лейн", "закрой попап"])
        self.assertEqual(finished, ["Найди Лейн", "закрой попап"])

    async def test_voice_controller_catches_task_exceptions(self) -> None:
        class _FailingSession(_FakeVoiceSession):
            async def run_task(
                self,
                task: str,
                *,
                timeout_s: float = 300.0,
                max_turns: int = 100,
            ) -> SessionResult:
                del task, timeout_s, max_turns
                raise RuntimeError("boom")

        loop = asyncio.get_running_loop()
        fake = _FailingSession()
        controller = VoiceController(fake, loop)
        controller.on_stream_chunk("Сделай что-нибудь", True)
        await asyncio.sleep(0)
        await controller.wait_idle()
        self.assertIn("error", fake.interrupts)

    def test_cli_parser_modes(self) -> None:
        parser = build_parser()
        run_args = parser.parse_args(["run", "Open browser", "--monitor", "DP-1", "--no-grammar"])
        self.assertEqual(
            (run_args.command, run_args.task, run_args.no_grammar), ("run", "Open browser", True)
        )
        chat_args = parser.parse_args(
            ["chat", "--effort", "low", "--temperature", "0.3", "--reasoning-budget", "96"]
        )
        self.assertEqual(
            (
                chat_args.command,
                chat_args.effort,
                chat_args.temperature,
                chat_args.reasoning_budget,
            ),
            ("chat", "low", 0.3, 96),
        )
        voice_args = parser.parse_args(["voice", "--dry-run", "--silence-ms", "400"])
        self.assertEqual(
            (voice_args.command, voice_args.dry_run, voice_args.silence_ms), ("voice", True, 400)
        )
        look_args = parser.parse_args(["look", "--save", "shot.bmp"])
        self.assertEqual((look_args.command, look_args.save), ("look", Path("shot.bmp")))
        tr_args = parser.parse_args(["trace", "trace.jsonl", "--out", "out.json"])
        self.assertEqual(
            (tr_args.command, tr_args.trace_jsonl, tr_args.out),
            ("trace", Path("trace.jsonl"), Path("out.json")),
        )

    def test_dataset_recorder_writes_png_and_jsonl(self) -> None:
        bmp = bytearray(54 + 8)
        bmp[0:2] = b"BM"
        bmp[10] = 54
        bmp[14] = 40
        bmp[18] = 1
        bmp[22] = 1
        bmp[26] = 1
        bmp[28] = 24
        bmp[54:57] = bytes((10, 20, 30))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_bmp = root / "frame_00.bmp"
            src_bmp.write_bytes(bytes(bmp))
            out_dir = root / "run1"
            recorder = DatasetRecorder()
            try:
                recorder.begin_task(out_dir)
                recorder.on_frame(1, str(src_bmp))
                records = (
                    TurnDatasetRecord(
                        1,
                        "Open",
                        True,
                        str(src_bmp),
                        "stamp",
                        "think",
                        '«done!"ok"»',
                        (),
                        None,
                        "stop",
                        50.0,
                        "додиктовка",
                    ),
                )
                ds_path = recorder.write_dataset(
                    out_dir, records, meta={"session_id": "s1", "monitor": "DP-1"}
                )
            finally:
                recorder.close()
            self.assertTrue((out_dir / "frames" / "turn_0001.png").is_file())
            row = json.loads(ds_path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["image"], "frames/turn_0001.png")
            self.assertEqual(row["reasoning"], "think")
            self.assertEqual(row["user_text"], "додиктовка")
            self.assertEqual(row["session_id"], "s1")


if __name__ == "__main__":
    unittest.main()
