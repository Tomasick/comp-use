"""Background lossless PNG frame recorder and LoRA `dataset.jsonl` writer."""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any

from core.png import bmp_file_to_png
from engine.ports import TurnDatasetRecord


class TaskCaptureHandle:
    """Per-task frame map and completion barrier isolating overlapping background saves."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self._lock = threading.Lock()
        self._frame_map: dict[int, str] = {}
        self._pending = 0
        self.done = threading.Event()
        self.done.set()

    def register_frame(self, turn_id: int) -> Path:
        """Reserve a PNG destination path for `turn_id` and mark the handle busy."""
        rel = f"frames/turn_{turn_id:04d}.png"
        with self._lock:
            self._frame_map[turn_id] = rel
            self._pending += 1
            self.done.clear()
        return self.out_dir / rel

    def finish_one(self) -> None:
        """Decrement pending PNG count and release waiters once all task frames finish."""
        with self._lock:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self.done.set()

    def wait(self, timeout: float | None = None) -> None:
        """Block until every PNG queued for this task has finished encoding."""
        self.done.wait(timeout=timeout)

    def snapshot_map(self) -> dict[int, str]:
        """Return a thread-safe copy of recorded `turn_id -> relative PNG path` entries."""
        with self._lock:
            return dict(self._frame_map)


class DatasetRecorder:
    """Encodes changed `/dev/shm/*.bmp` frames to lossless PNG off the hot path."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[Path, Path, TaskCaptureHandle] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._active_handle: TaskCaptureHandle | None = None
        self._worker = threading.Thread(target=self._loop, daemon=True, name="png-recorder")
        self._worker.start()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            src, dst, handle = item
            try:
                if src.is_file():
                    bmp_file_to_png(src, dst)
            except (OSError, ValueError):
                continue
            finally:
                handle.finish_one()
                self._queue.task_done()

    def begin_task(self, out_dir: Path) -> TaskCaptureHandle:
        """Bind a new task directory and return its isolated `TaskCaptureHandle`."""
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
        handle = TaskCaptureHandle(out_dir)
        with self._lock:
            self._active_handle = handle
        return handle

    def on_frame(self, turn_id: int, bmp_path: str) -> None:
        """Enqueue a captured BMP screenshot for background PNG encoding."""
        with self._lock:
            handle = self._active_handle
        if handle is None:
            return
        dst = handle.register_frame(turn_id)
        self._queue.put_nowait((Path(bmp_path), dst, handle))

    def write_dataset(
        self,
        out_dir: Path,
        records: tuple[TurnDatasetRecord, ...],
        *,
        meta: dict[str, Any],
        handle: TaskCaptureHandle | None = None,
        append: bool = False,
    ) -> Path:
        """Flush task PNG encodes and write/append `dataset.jsonl` without leaking future frames."""
        if handle is not None:
            handle.wait()
            frame_map = handle.snapshot_map()
        else:
            self._queue.join()
            with self._lock:
                active = self._active_handle
            frame_map = active.snapshot_map() if active is not None else {}

        lines: list[str] = []
        current_img: str | None = None
        for rec in records:
            if rec.turn_id in frame_map:
                current_img = frame_map[rec.turn_id]
            row = {
                "turn_id": rec.turn_id,
                **meta,
                "task": rec.task,
                "user_text": rec.user_text,
                "image": frame_map.get(rec.turn_id, current_img),
                "frame_changed": rec.frame_changed,
                "stamp": rec.stamp,
                "reasoning": rec.reasoning,
                "action": rec.action_text,
                "executed_steps": list(rec.executed_steps),
                "error": rec.error,
                "finish_reason": rec.finish_reason,
                "ttfa_ms": rec.ttfa_ms,
            }
            lines.append(json.dumps(row, ensure_ascii=False))
        out_path = out_dir / "dataset.jsonl"
        payload = "\n".join(lines) + ("\n" if lines else "")
        if append and out_path.exists():
            with out_path.open("a", encoding="utf-8") as fp:
                fp.write(payload)
        else:
            out_path.write_text(payload, encoding="utf-8")
        return out_path

    def close(self) -> None:
        """Wait for queued PNG writes and stop the background thread."""
        self._queue.put(None)
        self._worker.join(timeout=10.0)
