"""CPU-only streaming STT worker manager (GigaAM-v4 320ms ONNX + Silero VAD)."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from adapters.audio import AudioSource, build_ffmpeg_cmd, build_parec_cmd, create_audio_source
from adapters.desktop.job_object import ChildProcessJob
from adapters.stt_router import STTRouter


@dataclass(frozen=True, slots=True)
class SttConfig:
    """Configuration for the CPU GigaAM-v4 worker subprocess and audio capture."""

    python_bin: Path
    script_path: Path
    model_dir: Path
    future_ms: int = 320
    vad_threshold: float = 0.5
    silence_ms: int = 480
    onset_ms: int = 96
    preroll_ms: int = 192
    chunk_ms: int = 96
    audio_path: Path | None = None
    source: str | None = None
    startup_timeout_s: float = 30.0
    backend: str = "gigaam"
    worker_bin: Path | None = None
    lang: str = "ru"
    threads: int = 4
    beam: int = 4


def _drain_stderr(stream: IO[bytes] | None, ring: deque[str]) -> None:
    if stream is None:
        return
    try:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line:
                ring.append(line)
    except (OSError, ValueError):
        return


def _drain_stdout(stream: IO[bytes] | None, target: queue.Queue[bytes | None]) -> None:
    if stream is None:
        target.put(None)
        return
    try:
        for line in iter(stream.readline, b""):
            target.put(line)
    except (OSError, ValueError):
        return
    finally:
        target.put(None)


def _tail_text(ring: deque[str]) -> str:
    return " | ".join(ring)


AudioSourceFactory = Callable[[Path | None, str | None], AudioSource]


class GigaAMWorker:
    """Manages the CPU GigaAM-v4 worker subprocess and cross-platform PCM audio feed."""

    def __init__(
        self,
        config: SttConfig,
        *,
        audio_source_factory: AudioSourceFactory | None = None,
    ) -> None:
        self.config = config
        self._audio_source_factory = audio_source_factory or create_audio_source
        self.worker_proc: subprocess.Popen[bytes] | None = None
        self.audio_source: AudioSource | None = None
        self._stop = threading.Event()
        self._pump_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._worker_stderr: deque[str] = deque(maxlen=64)
        self._job = ChildProcessJob()

    def build_worker_cmd(self) -> list[str]:
        cfg = self.config
        if cfg.backend == "tinyasr":
            flags = (
                ("--model-dir", cfg.model_dir),
                ("--lang", cfg.lang),
                ("--threads", cfg.threads),
                ("--beam", cfg.beam),
                ("--vad-threshold", cfg.vad_threshold),
                ("--onset-ms", cfg.onset_ms),
                ("--silence-ms", cfg.silence_ms),
                ("--preroll-ms", cfg.preroll_ms),
                ("--chunk-ms", cfg.chunk_ms),
            )
            return [str(cfg.worker_bin), *(str(x) for pair in flags for x in pair)]
        flags = (
            ("--model-dir", cfg.model_dir),
            ("--future-ms", cfg.future_ms),
            ("--vad-threshold", cfg.vad_threshold),
            ("--onset-ms", cfg.onset_ms),
            ("--silence-ms", cfg.silence_ms),
            ("--preroll-ms", cfg.preroll_ms),
            ("--chunk-ms", cfg.chunk_ms),
        )
        return [
            str(cfg.python_bin),
            str(cfg.script_path),
            *(str(x) for pair in flags for x in pair),
        ]

    def build_audio_cmd(self) -> list[str]:
        """Build subprocess audio command (ffmpeg for files, `parec` on Linux)."""
        if self.config.audio_path is not None:
            return build_ffmpeg_cmd(self.config.audio_path)
        return build_parec_cmd(self.config.source)

    def _start_stdout_reader(self) -> None:
        if self._stdout_thread is not None or self.worker_proc is None:
            return
        self._stdout_queue = queue.Queue()
        self._stdout_thread = threading.Thread(
            target=_drain_stdout,
            args=(self.worker_proc.stdout, self._stdout_queue),
            daemon=True,
        )
        self._stdout_thread.start()

    def _pump_audio(self) -> None:
        if self.audio_source is None or self.worker_proc is None:
            return
        dst = self.worker_proc.stdin
        if dst is None:
            return
        try:
            while not self._stop.is_set():
                chunk = self.audio_source.read(1024)
                if not chunk:
                    break
                dst.write(chunk)
                dst.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            with contextlib.suppress(OSError):
                dst.close()

    def _wait_ready(self) -> bool:
        proc = self.worker_proc
        if proc is None or proc.stdout is None:
            return False
        self._start_stdout_reader()
        deadline = time.monotonic() + max(0.05, self.config.startup_timeout_s)
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = _tail_text(self._worker_stderr)
                raise TimeoutError(
                    f"STT worker did not report ready within {self.config.startup_timeout_s}s."
                    f" {detail}".strip()
                )
            try:
                line = self._stdout_queue.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue
            if line is None:
                detail = _tail_text(self._worker_stderr)
                raise RuntimeError(f"STT worker exited before ready. {detail}".strip())
            with contextlib.suppress(json.JSONDecodeError):
                ev = json.loads(line.decode("utf-8", "replace"))
                if ev.get("type") == "ready":
                    return True
        return False

    def _check_audio_exit(self) -> None:
        if self.audio_source is None or self._stop.is_set():
            return
        err = self.audio_source.check_error()
        if err:
            print(f"[stt] {err}", file=sys.stderr)
            raise RuntimeError(err)

    def _validate_paths(self) -> None:
        cfg = self.config
        if cfg.backend == "tinyasr":
            if cfg.worker_bin is None or not cfg.worker_bin.exists():
                raise FileNotFoundError(f"TinyASR worker binary not found: {cfg.worker_bin}")
            if not cfg.model_dir.exists():
                raise FileNotFoundError(f"STT model dir not found: {cfg.model_dir}")
            return
        for label, path in (
            ("STT python", cfg.python_bin),
            ("STT script", cfg.script_path),
            ("STT model dir", cfg.model_dir),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")

    def run(self, router: STTRouter, on_ready: Callable[[], None] | None = None) -> None:
        """Start worker + audio source and block reading NDJSON events until EOF or `stop()`."""
        self._stop.clear()
        self._validate_paths()
        self._worker_stderr.clear()
        self._stdout_thread = None
        env = {**os.environ, "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": ""}
        self.worker_proc = subprocess.Popen(
            self.build_worker_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._job.assign(self.worker_proc)
        threading.Thread(
            target=_drain_stderr, args=(self.worker_proc.stderr, self._worker_stderr), daemon=True
        ).start()
        try:
            if not self._wait_ready():
                return
            if on_ready is not None:
                on_ready()
            self.audio_source = self._audio_source_factory(
                self.config.audio_path, self.config.source
            )
            self.audio_source.start()
            self._pump_thread = threading.Thread(target=self._pump_audio, daemon=True)
            self._pump_thread.start()
            self._read_events(router)
            self._check_audio_exit()
        finally:
            self.stop()

    def _read_events(self, router: STTRouter) -> None:
        self._start_stdout_reader()
        while not self._stop.is_set():
            try:
                line = self._stdout_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            with contextlib.suppress(json.JSONDecodeError):
                ev = json.loads(line.decode("utf-8", "replace"))
                if isinstance(ev, dict):
                    router.handle(ev)

    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(queue.Full):
            self._stdout_queue.put_nowait(None)
        if self.audio_source is not None:
            self.audio_source.stop()
            self.audio_source = None
        if self.worker_proc is not None:
            self._terminate_proc(self.worker_proc)
            self.worker_proc = None
        self._stdout_thread = None
        self._job.close()

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
