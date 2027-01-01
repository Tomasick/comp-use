"""Generic subprocess NDJSON runner for pluggable CPU STT backends (Layer 1)."""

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
from typing import IO

from adapters.audio import AudioSource, build_ffmpeg_cmd, build_parec_cmd, create_audio_source
from adapters.desktop.job_object import ChildProcessJob
from adapters.stt.base import AudioSourceFactory, SttBackendSpec, SttCommonConfig
from adapters.stt_router import STTRouter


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


class SubprocessSttWorker:
    """Manages any CPU NDJSON STT worker subprocess and PCM audio feed."""

    def __init__(
        self,
        spec: SttBackendSpec,
        common: SttCommonConfig,
        *,
        audio_source_factory: AudioSourceFactory | None = None,
    ) -> None:
        self.spec = spec
        self.common = common
        self._audio_source_factory = audio_source_factory or create_audio_source
        self.worker_proc: subprocess.Popen[bytes] | None = None
        self.audio_source: AudioSource | None = None
        self._stop = threading.Event()
        self._pump_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._worker_stderr: deque[str] = deque(maxlen=64)
        self._job = ChildProcessJob()

    @property
    def backend_name(self) -> str:
        """Return the registered backend identifier."""
        return self.spec.name

    def build_worker_cmd(self) -> list[str]:
        """Build the subprocess command line delegated to the backend spec."""
        return self.spec.build_command(self.common)

    def build_audio_cmd(self) -> list[str]:
        """Build subprocess audio command (ffmpeg for files, `parec` on Linux)."""
        if self.common.audio_path is not None:
            return build_ffmpeg_cmd(self.common.audio_path)
        return build_parec_cmd(self.common.source)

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
        deadline = time.monotonic() + max(0.05, self.common.startup_timeout_s)
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = _tail_text(self._worker_stderr)
                raise TimeoutError(
                    f"STT worker ({self.spec.name}) did not report ready within "
                    f"{self.common.startup_timeout_s}s. {detail}".strip()
                )
            try:
                line = self._stdout_queue.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue
            if line is None:
                detail = _tail_text(self._worker_stderr)
                raise RuntimeError(
                    f"STT worker ({self.spec.name}) exited before ready. {detail}".strip()
                )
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

    def run(self, router: STTRouter, on_ready: Callable[[], None] | None = None) -> None:
        """Start worker + audio source and block reading NDJSON events until EOF or `stop()`."""
        self._stop.clear()
        self.spec.validate_paths()
        self._worker_stderr.clear()
        self._stdout_thread = None
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "CUDA_VISIBLE_DEVICES": "",
            **self.spec.extra_env(),
        }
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
                self.common.audio_path, self.common.source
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
        """Stop audio capture and terminate the worker subprocess."""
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
