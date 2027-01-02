"""Unit tests for pluggable STT registry and `TinyASRBackendSpec` (`src/adapters/stt/`)."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adapters.stt import (
    AudioSourceFactory,
    SttCommonConfig,
    SubprocessSttWorker,
    TinyASROptions,
    available_stt_backends,
    create_stt_worker,
    register_stt_backend,
)
from adapters.stt_router import STTRouter
from adapters.stt_text import Stabilizer
from app.voice import VoiceController
from engine.ports import SessionResult


class SttPluginArchitectureTest(unittest.TestCase):
    def test_tinyasr_command_includes_lid_eou_hotwords_and_low_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin, fake_dir = root / "tinyasr-worker", root / "tinyasr"
            fake_bin.write_bytes(b"")
            fake_dir.mkdir()
            lid_file = fake_dir / "tinylid.bin"
            lid_file.write_bytes(b"")
            opts = TinyASROptions(
                worker_bin=fake_bin,
                model_dir=fake_dir,
                lang="auto",
                langs=("ru", "en"),
                lid_model=lid_file,
                hotwords=("Reddit", "Gemini"),
                eou=False,
                low_cpu=True,
                context_score=1.25,
            )
            w = create_stt_worker("tinyasr", SttCommonConfig(), opts)
            assert isinstance(w, SubprocessSttWorker)
            cmd = w.build_worker_cmd()
            self.assertEqual(cmd[:3], [str(fake_bin), "--model-dir", str(fake_dir)])
            for token in (
                "--langs",
                "ru,en",
                "--lid-model",
                "--low-cpu",
                "--no-eou",
                "--hotword",
                "Reddit",
                "Gemini",
                "--context-score",
            ):
                self.assertIn(token, cmd)
            w.spec.validate_paths()

    def test_tinyasr_validation_checks_worker_and_lid_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin, fake_dir = root / "tinyasr-worker", root / "tinyasr"
            fake_bin.write_bytes(b"")
            fake_dir.mkdir()
            miss_bin = create_stt_worker(
                "tinyasr",
                SttCommonConfig(),
                TinyASROptions(worker_bin=root / "missing", model_dir=fake_dir),
            )
            assert isinstance(miss_bin, SubprocessSttWorker)
            with self.assertRaises(FileNotFoundError):
                miss_bin.spec.validate_paths()

            miss_lid = create_stt_worker(
                "tinyasr",
                SttCommonConfig(),
                TinyASROptions(
                    worker_bin=fake_bin, model_dir=fake_dir, lid_model=root / "no-lid.bin"
                ),
            )
            assert isinstance(miss_lid, SubprocessSttWorker)
            with self.assertRaises(FileNotFoundError):
                miss_lid.spec.validate_paths()

    def test_plugin_registry_supports_custom_backend(self) -> None:
        self.assertIn("gigaam", available_stt_backends())
        self.assertIn("tinyasr", available_stt_backends())

        class _FakeCustomWorker:
            backend_name = "mock-plugin"

            def run(self, router: STTRouter, on_ready: Callable[[], None] | None = None) -> None:
                del router, on_ready

            def stop(self) -> None:
                return None

        def _factory(
            common: SttCommonConfig, options: Any, audio_source_factory: AudioSourceFactory | None
        ) -> _FakeCustomWorker:
            del common, options, audio_source_factory
            return _FakeCustomWorker()

        register_stt_backend("mock-plugin", _factory)
        self.assertIn("mock-plugin", available_stt_backends())
        worker = create_stt_worker("MOCK-PLUGIN", SttCommonConfig(), None)
        self.assertEqual(worker.backend_name, "mock-plugin")
        with self.assertRaises(ValueError):
            create_stt_worker("does-not-exist", SttCommonConfig(), None)

    def test_stabilizer_fast_commits_worker_stable_prefix(self) -> None:
        stab = Stabilizer()
        delta = stab.feed_partial("открой Reddit сейчас", stable="открой Reddit")
        self.assertEqual(delta, "открой Reddit")
        self.assertEqual(stab.flush("открой Reddit сейчас"), "сейчас")

    def test_conjunction_clause_dispatches_parallel_mid_utterance(self) -> None:
        chunks: list[tuple[str, bool]] = []
        router = STTRouter()
        router.configure_streaming(
            on_stream_chunk=lambda t, fin: chunks.append((t, fin)), stream_split="clause"
        )
        router.handle({"type": "partial", "raw": "перейди на YouTube", "e2e": "перейди на YouTube"})
        router.handle(
            {"type": "partial", "raw": "перейди на YouTube и", "e2e": "перейди на YouTube и"}
        )
        self.assertEqual(chunks, [("перейди на YouTube", False)])
        router.handle(
            {
                "type": "partial",
                "raw": "перейди на YouTube и зайди на канал",
                "e2e": "перейди на YouTube и зайди на канал",
            }
        )
        router.handle(
            {
                "type": "voice_end",
                "raw": "перейди на YouTube и зайди на канал",
                "e2e": "перейди на YouTube и зайди на канал",
            }
        )
        self.assertEqual(chunks, [("перейди на YouTube", False), ("и зайди на канал", True)])

        short_chunks: list[tuple[str, bool]] = []
        short_router = STTRouter()
        short_router.configure_streaming(
            on_stream_chunk=lambda t, fin: short_chunks.append((t, fin)), stream_split="clause"
        )
        short_router.handle({"type": "partial", "raw": "скопируй и", "e2e": "скопируй и"})
        short_router.handle(
            {"type": "partial", "raw": "скопируй и вставь", "e2e": "скопируй и вставь"}
        )
        self.assertEqual(short_chunks, [])

    def test_committed_mode_ignores_mutable_partials_and_final_waits(self) -> None:
        committed_chunks: list[tuple[str, bool]] = []
        r = STTRouter()
        r.configure_streaming(
            on_stream_chunk=lambda t, fin: committed_chunks.append((t, fin)),
            stream_split="committed",
        )
        r.handle({"type": "partial", "raw": "Переведи наверх.", "e2e": "Переведи наверх."})
        r.handle({"type": "partial", "raw": "Переведи на русский.", "e2e": "Переведи на русский."})
        self.assertEqual(committed_chunks, [])
        r.handle(
            {
                "type": "voice_end",
                "raw": "Переведи на русский язык.",
                "e2e": "Переведи на русский язык.",
            }
        )
        self.assertEqual(committed_chunks, [("Переведи на русский язык.", True)])

        final_chunks: list[tuple[str, bool]] = []
        rf = STTRouter()
        rf.configure_streaming(
            on_stream_chunk=lambda t, fin: final_chunks.append((t, fin)), stream_split="final"
        )
        rf.handle(
            {
                "type": "partial",
                "raw": "Переведи наверх.",
                "e2e": "Переведи наверх.",
                "stable": "Переведи наверх.",
            }
        )
        self.assertEqual(final_chunks, [])
        rf.handle({"type": "voice_end", "raw": "Переведи наверх.", "e2e": "Переведи наверх."})
        self.assertEqual(final_chunks, [("Переведи наверх.", True)])


class VoiceParallelDispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_controller_starts_first_clause_and_injects_continuation(self) -> None:
        import asyncio

        started = asyncio.Event()
        gate = asyncio.Event()

        class _FakeSession:
            def __init__(self) -> None:
                self.tasks: list[str] = []
                self.injected: list[str] = []
                self.interrupts: list[str] = []

            def interrupt(self, reason: str = "interrupted") -> None:
                self.interrupts.append(reason)

            def reset(self) -> None:
                return None

            def inject_speech(self, text: str) -> None:
                self.injected.append(text)

            def drain_queued_speech(self) -> str:
                return ""

            async def run_task(
                self,
                task: str,
                *,
                timeout_s: float = 300.0,
                max_turns: int = 100,
                goal_anchor: str | None = None,
            ) -> SessionResult:
                del timeout_s, max_turns, goal_anchor
                self.tasks.append(task)
                started.set()
                await gate.wait()
                return SessionResult("done", "ok", ())

        fake = _FakeSession()
        ctrl = VoiceController(fake, asyncio.get_running_loop())
        ctrl.on_stream_chunk("перейди на YouTube", False)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        ctrl.on_stream_chunk("и зайди на канал", True)
        await asyncio.sleep(0)
        gate.set()
        await ctrl.wait_idle()

        self.assertEqual(fake.tasks, ["перейди на YouTube"])
        self.assertEqual(fake.injected, ["и зайди на канал"])
        self.assertEqual(fake.interrupts, [])


if __name__ == "__main__":
    unittest.main()
