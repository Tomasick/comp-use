"""Two-stage overlapped TTS pipeline with instant barge-in cancel (Layer 1)."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator, Callable

from adapters.tts.player import AudioPlayerPort
from adapters.tts.worker_client import TtsBackendPort
from core.tts_text import TtsChunker, normalize_for_tts

_TEXT_QUEUE_SIZE = 16
_PLAY_QUEUE_SIZE = 4


async def _single_chunk(data: bytes) -> AsyncIterator[bytes]:
    yield data


class AsyncTtsService:
    """Overlaps synthesis of chunk N+1 with playback of chunk N without blocking `AgentSession`."""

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
        self._text_q: asyncio.Queue[tuple[int, str]] = asyncio.Queue(maxsize=_TEXT_QUEUE_SIZE)
        self._play_q: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue(maxsize=_PLAY_QUEUE_SIZE)
        self._gen_id = 0
        self._synth_worker: asyncio.Task[None] | None = None
        self._play_worker: asyncio.Task[None] | None = None
        self._active_synth: asyncio.Task[bytes] | None = None
        self._active_play: asyncio.Task[None] | None = None
        self._synth_busy = False
        self._play_busy = False
        self._speaking = False
        self._on_speaking: Callable[[bool], None] | None = None
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._started = False

    def set_speaking_hook(self, callback: Callable[[bool], None] | None) -> None:
        """Register a callback notified whenever TTS transitions between idle and speaking."""
        self._on_speaking = callback

    def _set_speaking(self, speaking: bool) -> None:
        if self._speaking == speaking:
            return
        self._speaking = speaking
        if self._on_speaking is not None:
            with contextlib.suppress(Exception):
                self._on_speaking(speaking)

    def _sync_idle(self) -> None:
        is_idle = (
            self._text_q.empty()
            and self._play_q.empty()
            and not self._synth_busy
            and not self._play_busy
        )
        if is_idle:
            self._idle_event.set()
            self._set_speaking(False)

    async def start(self) -> None:
        """Start backend process/session and both overlapped pipeline workers."""
        if self._started:
            return
        await self._backend.start()
        self._started = True
        self._synth_worker = asyncio.create_task(self._synth_loop())
        self._play_worker = asyncio.create_task(self._play_loop())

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
            if self._text_q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._text_q.get_nowait()
            self._text_q.put_nowait((gen, text))
            self._idle_event.clear()
            self._set_speaking(True)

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

    def _drain_queue(
        self, queue: asyncio.Queue[tuple[int, str]] | asyncio.Queue[tuple[int, bytes]]
    ) -> None:
        while not queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()

    def cancel(self) -> None:
        """Immediately stop playback, discard queued chunks, and abort active synthesis."""
        self._gen_id += 1
        self._chunker.reset()
        self._drain_queue(self._text_q)
        self._drain_queue(self._play_q)
        self._backend.cancel_active()
        self._player.stop()
        for task in (self._active_synth, self._active_play):
            if task is not None and not task.done():
                task.cancel()
        self._synth_busy = False
        self._play_busy = False
        self._idle_event.set()
        self._set_speaking(False)

    async def wait_idle(self, timeout_s: float = 15.0) -> None:
        """Wait until queued synthesis and playback finish."""
        if self._idle_event.is_set():
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_s)

    async def _collect_pcm(self, gen: int, text: str) -> bytes:
        parts: list[bytes] = []
        async for chunk in self._backend.synthesize_stream(text):
            if gen != self._gen_id:
                return b""
            if chunk:
                parts.append(chunk)
        return b"".join(parts)

    async def _synth_loop(self) -> None:
        while True:
            gen, text = await self._text_q.get()
            if gen != self._gen_id:
                self._sync_idle()
                continue
            self._synth_busy = True
            task = asyncio.create_task(self._collect_pcm(gen, text))
            self._active_synth = task
            try:
                pcm = await task
                if pcm and gen == self._gen_id:
                    await self._play_q.put((gen, pcm))
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[tts] warning: {exc}", file=sys.stderr)
            finally:
                if self._active_synth is task:
                    self._active_synth = None
                    self._synth_busy = False
                self._sync_idle()

    async def _play_loop(self) -> None:
        while True:
            gen, pcm = await self._play_q.get()
            if gen != self._gen_id:
                self._sync_idle()
                continue
            self._play_busy = True
            task = asyncio.create_task(
                self._player.play_pcm_stream(
                    _single_chunk(pcm), sample_rate=self._backend.sample_rate
                )
            )
            self._active_play = task
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[tts] warning: {exc}", file=sys.stderr)
            finally:
                if self._active_play is task:
                    self._active_play = None
                    self._play_busy = False
                self._sync_idle()

    async def close(self) -> None:
        """Cancel active playback and shut down backend resources cleanly."""
        self.cancel()
        for worker in (self._synth_worker, self._play_worker):
            if worker is not None:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
        self._synth_worker = None
        self._play_worker = None
        await self._backend.close()
        self._started = False
