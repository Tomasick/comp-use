"""Unit tests for graceful `Ctrl+C` (`SIGINT`/`CancelledError`) shutdown in CLI."""

from __future__ import annotations

import argparse
import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from adapters.semantic import SemanticRouterConfig
from app import cli
from app.cli_voice import VoiceExecCtx, exec_voice
from app.runlog import AsyncLogSaver


class _FakeWorker:
    def __init__(self) -> None:
        self.backend_name = "tinyasr"
        self.stopped = False

    def run(self, _router: object, on_ready: object = None) -> None:
        del on_ready

    def stop(self) -> None:
        self.stopped = True


class _FakeShutdownSession:
    def __init__(self) -> None:
        self.monitor = SimpleNamespace(name="DP-1")
        self.interrupts: list[str] = []

    def interrupt(self, reason: str = "interrupted") -> None:
        self.interrupts.append(reason)

    def notify_voice_active(self, _active: bool) -> None:
        pass


def _make_voice_args() -> argparse.Namespace:
    return argparse.Namespace(
        no_log=True,
        no_trace=True,
        runs_dir=Path("runs"),
        audio=None,
        timeout=30.0,
        max_turns=10,
        stt_stop_words=(),
        stt_correction_words=(),
        stt_stream_split="committed",
        semantic_config=SemanticRouterConfig(enabled=False),
        semantic_enabled=False,
        semantic_model_dir=Path("stt/models/semantic-router"),
    )


class CliShutdownTest(unittest.IsolatedAsyncioTestCase):
    async def test_exec_voice_handles_cancelled_error_cleanly(self) -> None:
        loop = asyncio.get_running_loop()
        session = _FakeShutdownSession()
        worker = _FakeWorker()
        ctx = VoiceExecCtx(
            session=session,  # type: ignore[arg-type] - minimal session fake
            loop=loop,
            recorder=None,
            saver=AsyncLogSaver(),
            format_summary=lambda _res: "summary",
        )
        with (
            patch("app.cli_voice._load_cli_semantic_worker", return_value=None),
            patch("app.cli_voice.make_stt_worker", return_value=worker),
            patch("app.cli_voice._run_worker", side_effect=asyncio.CancelledError),
        ):
            rc = await exec_voice(_make_voice_args(), ctx)
        self.assertEqual(rc, 0)
        self.assertTrue(worker.stopped)
        self.assertEqual(session.interrupts, ["shutdown"])

    def test_main_catches_keyboard_interrupt_and_returns_130(self) -> None:
        args = argparse.Namespace(command="voice", dry_run=False)
        coro_mock = MagicMock()
        with (
            patch("app.cli.parse_cli_args", return_value=args),
            patch("app.cli._run_async_mode", return_value=coro_mock),
            patch("app.cli.asyncio.run", side_effect=KeyboardInterrupt),
        ):
            rc = cli.main(["voice"])
        self.assertEqual(rc, 130)


if __name__ == "__main__":
    unittest.main()
