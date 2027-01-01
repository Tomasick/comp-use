"""Async NDJSON client wrapping the isolated CPU-only `ov_worker` subprocess (Layer 1)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Protocol

from adapters.tts.config import TtsConfig


class TtsBackendPort(Protocol):
    """Streaming mono s16le PCM synthesis backend contract."""

    @property
    def sample_rate(self) -> int: ...

    async def start(self) -> None: ...

    def synthesize_stream(self, text: str) -> AsyncIterator[bytes]: ...

    def cancel_active(self) -> None: ...

    async def close(self) -> None: ...


class OmniVoiceWorkerClient:
    """Manages one resident CPU-only `adapters.tts.ov_worker` subprocess."""

    def __init__(self, cfg: TtsConfig, *, log_path: Path | None = None) -> None:
        self._cfg = cfg
        self._log_path = log_path
        self._proc: asyncio.subprocess.Process | None = None
        self._log_file: Any = None
        self._next_id = 1
        self._active_id = 0
        self.version = ""
        self.last_rss_mb = 0.0

    @property
    def sample_rate(self) -> int:
        """Native output sample rate for OmniVoice (24 kHz)."""
        return 24000

    @property
    def pid(self) -> int | None:
        """PID of the running worker subprocess, if started."""
        return self._proc.pid if self._proc is not None else None

    def _build_cmd(self) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "adapters.tts.ov_worker",
            "--lib",
            str(self._cfg.lib_path),
            "--model",
            str(self._cfg.model_path),
            "--codec",
            str(self._cfg.codec_path),
            "--lang",
            self._cfg.language,
            "--steps",
            str(self._cfg.num_step),
        ]
        if self._cfg.instruct:
            cmd.extend(["--instruct", self._cfg.instruct])
        if self._cfg.ref_audio is not None and self._cfg.ref_text:
            cmd.extend(["--ref-audio", str(self._cfg.ref_audio), "--ref-text", self._cfg.ref_text])
        return cmd

    async def start(self) -> None:
        if self._proc is not None:
            return
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        src_dir = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
        stderr_target: Any = asyncio.subprocess.PIPE
        if self._log_path is not None:
            self._log_file = self._log_path.open("a", encoding="utf-8")
            stderr_target = self._log_file
        self._proc = await asyncio.create_subprocess_exec(
            *self._build_cmd(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr_target,
            env=env,
            limit=8 * 1024 * 1024,
        )
        await self._wait_ready()

    async def _wait_ready(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RuntimeError("TTS worker failed to start")
        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=120.0)
        if not raw:
            await self.close()
            raise RuntimeError("TTS worker exited before becoming ready (check tts.log)")
        msg = json.loads(raw.decode("utf-8", "replace"))
        if msg.get("event") != "ready":
            await self.close()
            raise RuntimeError(f"TTS worker init failed: {msg.get('message', msg)}")
        self.version = str(msg.get("version", ""))
        self.last_rss_mb = float(msg.get("rss_mb", 0.0))

    def _send_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            return
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        proc.stdin.write(data)

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        if self._proc is None:
            await self.start()
        proc = self._proc
        if proc is None or proc.stdout is None or proc.stdin is None:
            raise RuntimeError("TTS worker is not running")
        req_id = self._next_id
        self._next_id += 1
        self._active_id = req_id
        self._send_json(
            {
                "cmd": "synth",
                "id": req_id,
                "text": text,
                "lang": self._cfg.language,
                "steps": self._cfg.num_step,
            }
        )
        await proc.stdin.drain()
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                raise RuntimeError("TTS worker terminated unexpectedly")
            msg = json.loads(raw.decode("utf-8", "replace"))
            msg_id = int(msg.get("id", -1))
            if msg_id != req_id:
                continue
            event = msg.get("event")
            if event == "pcm":
                yield base64.b64decode(msg["b64"])
            elif event == "done":
                self.last_rss_mb = float(msg.get("rss_mb", self.last_rss_mb))
                return
            elif event == "error":
                raise RuntimeError(str(msg.get("message", "synthesis error")))

    def cancel_active(self) -> None:
        if self._active_id > 0:
            self._send_json({"cmd": "cancel", "id": self._active_id})

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(OSError):
                if proc.stdin is not None:
                    data = b'{"cmd":"quit"}\n'
                    proc.stdin.write(data)
                    await proc.stdin.drain()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        if self._log_file is not None:
            with contextlib.suppress(OSError):
                self._log_file.close()
            self._log_file = None
