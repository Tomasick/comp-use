"""Asynchronous sentence-streaming TTS orchestrator with instant barge-in cancel (Layer 1)."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator

from adapters.tts.player import AudioPlayerPort
from adapters.tts.worker_client import TtsBackendPort
from core.tts_text import TtsChunker, normalize_for_tts

_QUEUE_SIZE = 8


class AsyncTtsService:
    """Queues spoken reply sentences and streams PCM audio without blocking `AgentSession`."""

    def __init__(
        self,
        backend: TtsBackendPort,
        player: AudioPlayerPort,
        *,
        language: str = "ru",
        stream_sentences: bool = True,
        normalize_numbers: bool = True,
    ) -> None:
        self._backend = backend
        self._player = player
        self._language = language
        self._stream_sentences = stream_sentences
        self._normalize_numbers = normalize_numbers
        self._chunker = TtsChunker()
        self._queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue(maxsize=_QUEUE_SIZE)
        self._gen_id = 0
        self._worker: asyncio.Task[None] | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._started = False

    async def start(self) -> None:
        """Start backend process/session and background playback consumer loop."""
        if self._started:
            return
        await self._backend.start()
        self._started = True
        self._worker = asyncio.create_task(self._run_loop())

    def _enqueue_chunks(self, raw_chunks: list[str]) -> None:
        gen = self._gen_id
        for raw in raw_chunks:
            text = (
                normalize_for_tts(raw, lang=self._language)
                if self._normalize_numbers
                else raw.strip()
            )
            if not text:
                continue
            if self._queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._queue.get_nowait()
            self._queue.put_nowait((gen, text))
            self._idle_event.clear()

    def on_answer_delta(self, delta: str, *, reset: bool = False) -> None:
        """Feed one streamed `answer`/`done`/`fail` text delta."""
        if reset:
            self.cancel()
        if not self._stream_sentences:
            return
        self._enqueue_chunks(self._chunker.feed_delta(delta, reset=False))

    def on_answer_final(self, text: str) -> None:
        """Flush any unseen tail from the terminal reply text."""
        self._enqueue_chunks(self._chunker.finish(text))

    def cancel(self) -> None:
        """Immediately stop playback, discard queued sentences, and abort active synthesis."""
        self._gen_id += 1
        self._chunker.reset()
        while not self._queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        self._backend.cancel_active()
        self._player.stop()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        self._idle_event.set()

    async def wait_idle(self, timeout_s: float = 15.0) -> None:
        """Wait until queued speech finishes playing (used in single-shot `run` mode)."""
        if self._idle_event.is_set():
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_s)

    async def _speak_one(self, gen: int, text: str) -> None:
        if gen != self._gen_id:
            return

        async def _guarded_chunks() -> AsyncIterator[bytes]:
            async for chunk in self._backend.synthesize_stream(text):
                if gen != self._gen_id:
                    return
                yield chunk

        await self._player.play_pcm_stream(_guarded_chunks(), sample_rate=24000)

    async def _run_loop(self) -> None:
        while True:
            gen, text = await self._queue.get()
            if gen != self._gen_id:
                self._maybe_mark_idle()
                continue
            task = asyncio.create_task(self._speak_one(gen, text))
            self._active_task = task
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[tts] warning: {exc}", file=sys.stderr)
            finally:
                if self._active_task is task:
                    self._active_task = None
                self._maybe_mark_idle()

    def _maybe_mark_idle(self) -> None:
        if self._queue.empty() and self._active_task is None:
            self._idle_event.set()

    async def close(self) -> None:
        """Cancel active playback and shut down backend resources cleanly."""
        self.cancel()
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        await self._backend.close()
        self._started = False
