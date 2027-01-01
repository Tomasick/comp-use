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


if __name__ == "__main__":
    unittest.main()
