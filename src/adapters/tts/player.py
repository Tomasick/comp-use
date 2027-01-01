"""Streaming raw PCM audio playback adapter (`pw-play` / `paplay` / `aplay`, Layer 1)."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import sys
from collections.abc import AsyncIterator
from typing import Protocol

_LEAD_PAD_MS = 120
_TAIL_PAD_MS = 200


class AudioPlayerPort(Protocol):
    """Plays streamed 16-bit LE mono PCM bytes with immediate `stop()` support."""

    async def play_pcm_stream(
        self, chunks: AsyncIterator[bytes], *, sample_rate: int = 24000
    ) -> None: ...

    def stop(self) -> None: ...


def detect_pcm_player_cmd(sample_rate: int = 24000, device: str | None = None) -> list[str] | None:
    """Return the lowest-latency available raw PCM playback command for the current OS."""
    if shutil.which("pw-play"):
        cmd = [
            "pw-play",
            "--raw",
            "--rate",
            str(sample_rate),
            "--channels",
            "1",
            "--format",
            "s16",
            "--latency",
            "40ms",
        ]
        if device:
            cmd.extend(["--target", device])
        cmd.append("-")
        return cmd
    if shutil.which("paplay"):
        cmd = [
            "paplay",
            "--raw",
            f"--rate={sample_rate}",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=40",
        ]
        if device:
            cmd.extend(["-d", device])
        return cmd
    if shutil.which("aplay"):
        cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
        if device:
            cmd.extend(["-D", device])
        cmd.append("-")
        return cmd
    return None


class SubprocessAudioPlayer:
    """Streams raw s16le PCM straight into `pw-play`/`paplay`/`aplay` stdin."""

    def __init__(self, *, device: str | None = None) -> None:
        self._device = device
        self._proc: asyncio.subprocess.Process | None = None
        self._stopped = False

    def stop(self) -> None:
        """Immediately terminate active playback (< 20 ms)."""
        self._stopped = True
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.terminate()

    async def _close_proc(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is not None and not proc.stdin.is_closing():
            with contextlib.suppress(OSError):
                proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()

    async def play_pcm_stream(
        self, chunks: AsyncIterator[bytes], *, sample_rate: int = 24000
    ) -> None:
        cmd = detect_pcm_player_cmd(sample_rate=sample_rate, device=self._device)
        if cmd is None:
            print("[tts] warning: no PCM player found (install pw-play or paplay)", file=sys.stderr)
            return
        self._stopped = False
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._proc = proc
        try:
            await self._pump_chunks(proc, chunks, sample_rate)
        finally:
            if self._proc is proc:
                self._proc = None
            if self._stopped and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
            await self._close_proc(proc)

    async def _pump_chunks(
        self,
        proc: asyncio.subprocess.Process,
        chunks: AsyncIterator[bytes],
        sample_rate: int,
    ) -> None:
        if proc.stdin is None:
            return
        wrote_any = False
        lead_pad = b"\x00" * (sample_rate * 2 * _LEAD_PAD_MS // 1000)
        tail_pad = b"\x00" * (sample_rate * 2 * _TAIL_PAD_MS // 1000)
        async for chunk in chunks:
            if self._stopped or proc.returncode is not None:
                return
            if not chunk:
                continue
            try:
                if not wrote_any:
                    proc.stdin.write(lead_pad)
                    wrote_any = True
                proc.stdin.write(chunk)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        if wrote_any and not self._stopped and proc.returncode is None:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                proc.stdin.write(tail_pad)
                await proc.stdin.drain()
