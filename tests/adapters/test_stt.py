"""Unit tests for the Layer 1 CPU STT adapter (`src/adapters/stt.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adapters.stt import GigaAMWorker, SttConfig
from adapters.stt_router import STTRouter
from adapters.stt_stream import (
    ClauseChunker,
    SttLogger,
    classify_speech_intent,
    format_dual_head_text,
)
from adapters.stt_text import BargeInDetector, Stabilizer, is_noise_utterance


class SttAdapterTest(unittest.TestCase):
    def test_stabilizer_commits_only_confirmed_prefix(self) -> None:
        stab = Stabilizer()
        self.assertEqual(stab.feed_partial("открой браузер"), "")
        self.assertEqual(stab.feed_partial("открой браузер сейчас"), "открой браузер")
        self.assertEqual(stab.flush("открой браузер сейчас пожалуйста"), "сейчас пожалуйста")
        self.assertEqual(stab.committed, [])

    def test_barge_in_matches_once_and_resets(self) -> None:
        det = BargeInDetector()
        self.assertEqual(det.check("открой терминал"), ("", False))
        self.assertEqual(det.check("открой терминал Стоп!"), ("стоп", True))
        self.assertEqual(det.check("открой терминал Стоп! отмена"), ("", False))
        det.reset()
        self.assertEqual(det.check("Отмена,"), ("отмена", True))
        det.reset()
        self.assertEqual(det.check("Stop."), ("stop", True))

    def test_noise_filter(self) -> None:
        self.assertTrue(is_noise_utterance(""))
        self.assertTrue(is_noise_utterance("эм, угу"))
        self.assertTrue(is_noise_utterance("а"))
        self.assertTrue(is_noise_utterance("Ааа."))
        self.assertTrue(is_noise_utterance("Ммм."))
        self.assertTrue(is_noise_utterance("Эээ, угууу"))
        self.assertFalse(is_noise_utterance("Да."))
        self.assertFalse(is_noise_utterance("Ок."))
        self.assertFalse(is_noise_utterance("открой firefox"))

    def test_router_suppresses_utterance_after_barge_in(self) -> None:
        barges: list[str] = []
        utterances: list[str] = []
        router = STTRouter(on_barge=barges.append, on_utterance=utterances.append)
        router.handle({"type": "partial", "raw": "стоп", "e2e": "Стоп"})
        router.handle({"type": "voice_end", "raw": "стоп", "e2e": "Стоп."})
        self.assertEqual(barges, ["стоп"])
        self.assertEqual(utterances, [])

        router.handle({"type": "voice_end", "raw": "открой чат", "e2e": "Открой чат."})
        self.assertEqual(utterances, ["Открой чат."])

    def test_router_voice_hooks_fire_on_noise_and_level(self) -> None:
        starts: list[bool] = []
        ends: list[bool] = []
        levels: list[tuple[float, float]] = []
        utterances: list[str] = []
        router = STTRouter(on_utterance=utterances.append)
        router.set_voice_hooks(
            on_voice_start=lambda: starts.append(True),
            on_voice_end=lambda: ends.append(True),
            on_level=lambda rms, vad: levels.append((rms, vad)),
        )
        router.handle({"type": "voice_start", "ts": 1.0})
        router.handle({"type": "level", "rms": 0.42, "vad": 0.9})
        router.handle({"type": "partial", "raw": "эм", "e2e": "эм"})
        router.handle({"type": "voice_end", "raw": "эм", "e2e": "эм"})
        self.assertEqual(starts, [True])
        self.assertEqual(levels, [(0.42, 0.9)])
        self.assertEqual(utterances, [])
        self.assertEqual(ends, [True])

    def test_worker_command_builders(self) -> None:
        cfg = SttConfig(
            python_bin=Path("stt/python"),
            script_path=Path("stt/worker.py"),
            model_dir=Path("stt/model"),
            source="alsa_input.test",
        )
        worker = GigaAMWorker(cfg)
        self.assertIn("--model-dir", worker.build_worker_cmd())
        self.assertEqual(worker.build_audio_cmd()[:2], ["parec", "--format=s16le"])
        self.assertIn("alsa_input.test", worker.build_audio_cmd())

        file_worker = GigaAMWorker(
            SttConfig(
                python_bin=Path("stt/python"),
                script_path=Path("stt/worker.py"),
                model_dir=Path("stt/model"),
                audio_path=Path("sample.wav"),
            )
        )
        self.assertEqual(file_worker.build_audio_cmd()[0], "ffmpeg")

    def test_tinyasr_worker_command_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin, fake_dir = root / "tinyasr-worker", root / "tinyasr"
            fake_bin.write_bytes(b"")
            fake_dir.mkdir()
            p, s = Path("u"), Path("u.py")
            w = GigaAMWorker(SttConfig(p, s, fake_dir, backend="tinyasr", worker_bin=fake_bin))
            self.assertEqual(
                w.build_worker_cmd()[:3], [str(fake_bin), "--model-dir", str(fake_dir)]
            )
            self.assertIn("ru", w.build_worker_cmd())
            w._validate_paths()
            miss = GigaAMWorker(SttConfig(p, s, fake_dir, backend="tinyasr", worker_bin=root / "x"))
            with self.assertRaises(FileNotFoundError):
                miss._validate_paths()

    def test_streaming_clause_dispatch_and_tail_dedup(self) -> None:
        chunks: list[tuple[str, bool]] = []
        router = STTRouter()
        router.configure_streaming(on_stream_chunk=lambda t, fin: chunks.append((t, fin)))
        # Comma must NOT split prematurely.
        router.handle({"type": "partial", "raw": "вот это", "e2e": "Вот это,"})
        router.handle({"type": "partial", "raw": "вот это видео", "e2e": "Вот это, видео"})
        self.assertEqual(chunks, [])
        router.handle({"type": "voice_end", "raw": "вот это видео", "e2e": "Вот это, видео."})
        self.assertEqual(chunks, [("Вот это, видео.", True)])
        chunks.clear()
        # Sentence boundary DOES stream-dispatch immediately.
        router.handle({"type": "partial", "raw": "закрой вкладку", "e2e": "Закрой вкладку."})
        router.handle(
            {"type": "partial", "raw": "закрой вкладку открой", "e2e": "Закрой вкладку. Открой"}
        )
        self.assertEqual(chunks, [("Закрой вкладку.", False)])
        router.handle(
            {
                "type": "voice_end",
                "raw": "закрой вкладку открой ютуб",
                "e2e": "Закрой вкладку. Открой YouTube.",
            }
        )
        self.assertEqual(
            chunks,
            [
                ("Закрой вкладку.", False),
                ("Открой YouTube. (raw: открой ютуб)", True),
            ],
        )

    def test_unpunctuated_single_sentence_does_not_split_mid_sentence(self) -> None:
        chunker = ClauseChunker()
        phrase = "Да, только ты на пост какой-то нажал, перейди назад"
        self.assertIsNone(chunker.feed_delta_parts(phrase, is_noise=is_noise_utterance))
        self.assertEqual(chunker.flush("", is_noise=is_noise_utterance), phrase)

        self.assertEqual(
            chunker.feed_delta_parts("Первое предложение.", is_noise=is_noise_utterance),
            ("Первое предложение.", ""),
        )
        self.assertEqual(chunker.flush("Второе.", is_noise=is_noise_utterance), "Второе.")

    def test_correction_word_fires_without_suppressing_utterance(self) -> None:
        corrections: list[str] = []
        chunks: list[tuple[str, bool]] = []
        router = STTRouter()
        router.configure_streaming(
            on_stream_chunk=lambda t, fin: chunks.append((t, fin)),
            on_correction=corrections.append,
        )
        router.handle({"type": "partial", "raw": "нет чуть", "e2e": "Нет, чуть"})
        router.handle({"type": "voice_end", "raw": "нет чуть ниже", "e2e": "Нет, чуть ниже."})
        self.assertEqual(corrections, ["нет"])
        self.assertEqual(chunks, [("Нет, чуть ниже.", True)])

    def test_wait_ready_times_out_on_stalled_worker(self) -> None:
        import os
        from pathlib import Path
        from typing import Any, cast

        from adapters.stt import GigaAMWorker, SttConfig

        r_fd, w_fd = os.pipe()
        worker = GigaAMWorker(
            SttConfig(Path("py"), Path("s.py"), Path("m"), startup_timeout_s=0.08)
        )

        class _FakeProc:
            stdout = os.fdopen(r_fd, "rb", buffering=0)

        fake = _FakeProc()
        worker.worker_proc = cast(Any, fake)
        try:
            with self.assertRaises(TimeoutError):
                worker._wait_ready()
        finally:
            os.close(w_fd)
            fake.stdout.close()

    def test_correction_word_only_triggers_near_utterance_start(self) -> None:
        corrections: list[str] = []
        router = STTRouter()
        router.configure_streaming(on_correction=corrections.append)
        router.handle(
            {
                "type": "partial",
                "raw": "эмбицил у тебя шорты были включены куда он делся",
                "e2e": "Эмбицилл, у тебя шорцы был включён. Куда он делся?",
            }
        )
        router.handle({"type": "voice_end", "raw": "", "e2e": ""})
        self.assertEqual(corrections, [])

        router.handle({"type": "partial", "raw": "куда ты нажал", "e2e": "Куда ты нажал"})
        router.handle({"type": "voice_end", "raw": "куда ты нажал", "e2e": "Куда ты нажал?"})
        self.assertEqual(corrections, ["куда"])

    def test_stt_logger_writes_monotonic_jsonl_and_skips_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "stt.jsonl"
            logger = SttLogger(log_path)
            logger.log_event({"type": "voice_start", "ts": 0.1, "mono_ns": 1_000_000})
            logger.log_event({"type": "level", "rms": 0.2, "vad": 0.9})
            logger.log_event(
                {
                    "type": "partial",
                    "ts": 0.3,
                    "mono_ns": 2_000_000,
                    "infer_ms": 12.5,
                    "raw": "ниже",
                    "e2e": "Ниже",
                }
            )
            logger.log_action("stream_dispatch", "Ниже")
            logger.log_event({"type": "voice_end", "ts": 0.7, "mono_ns": 3_000_000, "e2e": "Ниже."})
            final_ms = logger.log_action("final_dispatch", "Ниже.")
            logger.close()

            self.assertIsNotNone(final_ms)
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(
                [r["type"] for r in rows],
                ["voice_start", "partial", "action", "voice_end", "action"],
            )
            self.assertIsNotNone(rows[1]["since_start_ms"])
            self.assertIsNotNone(rows[4]["since_start_ms"])
            self.assertEqual(rows[1]["infer_ms"], 12.5)

    def test_classify_speech_intent(self) -> None:
        self.assertEqual(classify_speech_intent("О, да, вот так вот!"), "confirm")
        self.assertEqual(classify_speech_intent("Отлично, молодец."), "confirm")
        self.assertEqual(classify_speech_intent("Хорошо, хватит"), "command")
        self.assertEqual(classify_speech_intent("Нет."), "correction_pause")
        self.assertEqual(classify_speech_intent("Нет, не туда."), "correction_pause")
        self.assertEqual(classify_speech_intent("Подожди."), "correction_pause")
        self.assertEqual(classify_speech_intent("Новая сессия."), "reset")
        self.assertEqual(classify_speech_intent("Да, открой его"), "command")
        self.assertEqual(classify_speech_intent("Нет, перейди на YouTube."), "command")
        self.assertEqual(classify_speech_intent("Yeah."), "confirm")
        self.assertEqual(classify_speech_intent("Yes."), "confirm")

    def test_dual_head_attaches_raw_only_when_heads_differ(self) -> None:
        self.assertEqual(
            format_dual_head_text("Открой вкладку.", "открой вкладку"), "Открой вкладку."
        )
        self.assertEqual(
            format_dual_head_text("Зайди на Редди.", "зайди на редд"),
            "Зайди на Редди. (raw: зайди на редд)",
        )
        self.assertEqual(format_dual_head_text("Ёлка.", "елка"), "Ёлка.")
        self.assertEqual(
            format_dual_head_text("Вниз чуть-чуть.", "вниз чуть чуть"), "Вниз чуть-чуть."
        )
        self.assertEqual(format_dual_head_text("Ещё, где-то.", "еще где то"), "Ещё, где-то.")

        chunker = ClauseChunker()
        first = chunker.feed_delta_parts(
            "Закрой вкладку.", is_noise=is_noise_utterance, raw="закрой вкладку"
        )
        self.assertEqual(first, ("Закрой вкладку.", "закрой вкладку"))
        second = chunker.flush(
            "Зайди на Редди.",
            is_noise=is_noise_utterance,
            raw="закрой вкладку зайди на редд",
        )
        self.assertEqual(second, "Зайди на Редди. (raw: зайди на редд)")

    def test_empty_e2e_falls_back_to_raw_and_barge_preserves_command_tail(self) -> None:
        barges: list[str] = []
        chunks: list[tuple[str, bool]] = []
        utterances: list[str] = []
        router = STTRouter(on_barge=barges.append, on_utterance=utterances.append)
        router.configure_streaming(on_stream_chunk=lambda t, fin: chunks.append((t, fin)))

        # Empty E2E head on non-noise speech must fall back to raw.
        router.handle(
            {
                "type": "voice_end",
                "raw": "и переведи страницу на русский язык",
                "e2e": "",
            }
        )
        self.assertEqual(chunks, [("и переведи страницу на русский язык", True)])
        self.assertEqual(utterances, ["и переведи страницу на русский язык"])

        chunks.clear()
        utterances.clear()
        # Leading stop-word triggers barge-in immediately, while >=2-word command tail still runs.
        router.handle({"type": "partial", "raw": "стоп закрой", "e2e": "Стоп, закрой"})
        router.handle(
            {
                "type": "voice_end",
                "raw": "стоп закрой телеграм и гугл хром",
                "e2e": "Стоп, закрой Телеграм и Гугл Хром.",
            }
        )
        self.assertEqual(barges, ["стоп"])
        self.assertEqual(chunks, [("закрой Телеграм и Гугл Хром.", True)])
        self.assertEqual(utterances, ["закрой Телеграм и Гугл Хром."])

        chunks.clear()
        utterances.clear()
        barges.clear()
        # Pure stop phrases dispatch no follow-up command.
        router.handle({"type": "partial", "raw": "стоп хватит", "e2e": "Стоп, хватит"})
        router.handle({"type": "voice_end", "raw": "стоп хватит", "e2e": "Стоп, хватит."})
        self.assertEqual(barges, ["стоп"])
        self.assertEqual(chunks, [])
        self.assertEqual(utterances, [])

        # "Sure." must classify as confirm so idle voice filtering drops it.
        self.assertEqual(classify_speech_intent("Sure."), "confirm")
        self.assertEqual(classify_speech_intent("Okay."), "confirm")


if __name__ == "__main__":
    unittest.main()
