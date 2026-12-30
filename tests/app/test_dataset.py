"""Unit tests for per-task `DatasetRecorder` handles and `AsyncLogSaver`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.dataset import DatasetRecorder
from app.runlog import AsyncLogSaver, LogSaveJob
from core.types import HarnessConfig
from engine.ports import TurnDatasetRecord
from engine.session import SessionResult, TurnMetrics


def _tiny_bmp(color: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    bmp = bytearray(54 + 8)
    bmp[0:2] = b"BM"
    bmp[10] = 54
    bmp[14] = 40
    bmp[18] = 1
    bmp[22] = 1
    bmp[26] = 1
    bmp[28] = 24
    bmp[54:57] = bytes(color)
    return bytes(bmp)


class DatasetAndAsyncLogTest(unittest.IsolatedAsyncioTestCase):
    def test_static_first_turn_does_not_leak_future_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bmp = root / "f2.bmp"
            bmp.write_bytes(_tiny_bmp())
            out_dir = root / "run"
            recorder = DatasetRecorder()
            try:
                handle = recorder.begin_task(out_dir)
                recorder.on_frame(2, str(bmp))
                records = (
                    TurnDatasetRecord(
                        1, "q", False, None, "s1", "", "«noop!»", (), None, "stop", 1.0
                    ),
                    TurnDatasetRecord(
                        2, "q", True, str(bmp), "s2", "", '«done!"ok"»', (), None, "stop", 2.0
                    ),
                )
                ds = recorder.write_dataset(
                    out_dir, records, meta={"session_id": "s"}, handle=handle
                )
            finally:
                recorder.close()
            rows = [json.loads(line) for line in ds.read_text(encoding="utf-8").splitlines()]
            self.assertIsNone(rows[0]["image"])
            self.assertEqual(rows[1]["image"], "frames/turn_0002.png")

    def test_concurrent_task_handles_stay_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b1, b2 = root / "b1.bmp", root / "b2.bmp"
            b1.write_bytes(_tiny_bmp((1, 2, 3)))
            b2.write_bytes(_tiny_bmp((4, 5, 6)))
            d1, d2 = root / "run1", root / "run2"
            recorder = DatasetRecorder()
            try:
                h1 = recorder.begin_task(d1)
                recorder.on_frame(1, str(b1))
                h2 = recorder.begin_task(d2)
                recorder.on_frame(2, str(b2))
                r1 = (
                    TurnDatasetRecord(
                        1, "t1", True, str(b1), "", "", "«noop!»", (), None, "stop", 1.0
                    ),
                )
                r2 = (
                    TurnDatasetRecord(
                        2, "t2", True, str(b2), "", "", "«noop!»", (), None, "stop", 1.0
                    ),
                )
                ds1 = recorder.write_dataset(d1, r1, meta={"session_id": "s"}, handle=h1)
                ds2 = recorder.write_dataset(d2, r2, meta={"session_id": "s"}, handle=h2)
            finally:
                recorder.close()
            self.assertEqual(
                json.loads(ds1.read_text(encoding="utf-8"))["image"], "frames/turn_0001.png"
            )
            self.assertEqual(
                json.loads(ds2.read_text(encoding="utf-8"))["image"], "frames/turn_0002.png"
            )
            self.assertTrue((d1 / "frames" / "turn_0001.png").is_file())
            self.assertFalse((d1 / "frames" / "turn_0002.png").exists())
            self.assertTrue((d2 / "frames" / "turn_0002.png").is_file())

    async def test_async_log_saver_flushes_run_and_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bmp = root / "f1.bmp"
            bmp.write_bytes(_tiny_bmp())
            out_dir = root / "run_async"
            recorder = DatasetRecorder()
            saver = AsyncLogSaver()
            try:
                handle = recorder.begin_task(out_dir)
                recorder.on_frame(1, str(bmp))
                turn = TurnMetrics(1, True, 10.0, 20.0, 100, 5, 50, "stop", '«done!"ok"»', None, 0)
                rec = TurnDatasetRecord(
                    1, "t", True, str(bmp), "", "", '«done!"ok"»', (), None, "stop", 15.0
                )
                res = SessionResult("done", "ok", (turn,), (), (rec,))
                saver.schedule(
                    LogSaveJob(
                        out_dir,
                        "t",
                        res,
                        "DP-1",
                        "s1",
                        HarnessConfig(),
                        {"session_id": "s1"},
                        recorder,
                        handle,
                    )
                )
                await saver.flush()
            finally:
                recorder.close()
            self.assertTrue((out_dir / "run.json").is_file())
            self.assertTrue((out_dir / "turns.jsonl").is_file())
            self.assertTrue((out_dir / "dataset.jsonl").is_file())
            self.assertTrue((out_dir / "frames" / "turn_0001.png").is_file())

    def test_corrupt_bmp_does_not_kill_worker_or_hang_wait(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.bmp"
            bad.write_bytes(b"NOT_A_BMP")
            out_dir = root / "run_bad"
            recorder = DatasetRecorder()
            try:
                handle = recorder.begin_task(out_dir)
                recorder.on_frame(1, str(bad))
                self.assertTrue(handle.done.wait(timeout=2.0))
            finally:
                recorder.close()

    def test_make_run_dir_avoids_same_second_collisions(self) -> None:
        from app.runlog import make_run_dir

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            d1 = make_run_dir(runs, "same task")
            d2 = make_run_dir(runs, "same task")
            self.assertNotEqual(d1, d2)
            self.assertTrue(d1.is_dir() and d2.is_dir())


if __name__ == "__main__":
    unittest.main()
