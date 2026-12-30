"""Subprocess-backed PCM audio source for `parec` (Linux) and `ffmpeg` (file mode)."""

from __future__ import annotations

import contextlib
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import IO

from adapters.audio.base import SAMPLE_RATE


def build_ffmpeg_cmd(audio_path: Path) -> list[str]:
    """Decode any audio file into raw 16 kHz mono signed 16-bit LE PCM via ffmpeg."""
    return [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-",
    ]


def build_parec_cmd(source: str | None = None) -> list[str]:
    """Build PipeWire/PulseAudio `parec` microphone capture command (Linux)."""
    cmd = ["parec", "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1", "--latency-msec=32"]
    if source:
        cmd.extend(["-d", source])
    return cmd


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


class SubprocessAudioSource:
    """Reads raw PCM bytes from a child process stdout (`parec` or `ffmpeg`)."""

    def __init__(self, cmd: list[str], *, check_exit: bool = True) -> None:
        self.cmd = list(cmd)
        self._check_exit = check_exit
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: deque[str] = deque(maxlen=64)

    def start(self) -> None:
        self._stderr.clear()
        self._proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        threading.Thread(
            target=_drain_stderr, args=(self._proc.stderr, self._stderr), daemon=True
        ).start()

    def read(self, max_bytes: int = 1024) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return b""
        try:
            return proc.stdout.read(max_bytes)
        except (OSError, ValueError):
            return b""

    def check_error(self) -> str | None:
        proc = self._proc
        if proc is None or not self._check_exit:
            return None
        rc = proc.poll()
        if rc is None or rc == 0:
            return None
        detail = " | ".join(self._stderr)
        return f"STT audio capture failed (exit {rc}): {detail}".strip()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
