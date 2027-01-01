"""NDJSON event router for CPU streaming STT (Layer 1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from adapters.stt_stream import DEFAULT_CORRECTION_WORDS, ClauseChunker, format_dual_head_text
from adapters.stt_text import (
    BargeInDetector,
    Stabilizer,
    is_noise_utterance,
    resolve_utterance_text,
    strip_leading_stop_words,
)


class STTRouter:
    """Routes worker NDJSON events into partials, voice hooks, barge-ins, and utterances."""

    def __init__(
        self,
        *,
        on_barge: Callable[[str], None] | None = None,
        on_utterance: Callable[[str], None] | None = None,
        on_partial: Callable[[str, str], None] | None = None,
        stop_words: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.stabilizer = Stabilizer()
        self.barge = BargeInDetector(stop_words)
        self._correction = BargeInDetector(DEFAULT_CORRECTION_WORDS, max_word_index=2)
        self._chunker = ClauseChunker()
        self.barge_triggered = False
        self.on_barge = on_barge
        self.on_utterance = on_utterance
        self.on_partial = on_partial
        self._on_voice_start: Callable[[], None] | None = None
        self._on_voice_end: Callable[[], None] | None = None
        self._on_level: Callable[[float, float], None] | None = None
        self._voice_state_hooks: list[Callable[[bool], None]] = []
        self._on_stream_chunk: Callable[[str, bool], None] | None = None
        self._on_stream_parts: Callable[[str, str, bool], None] | None = None
        self._on_correction: Callable[[str], None] | None = None
        self._on_event: Callable[[dict[str, Any]], None] | None = None
        self._stream_split: str = "sentence"

    def set_voice_hooks(
        self,
        *,
        on_voice_start: Callable[[], None] | None = None,
        on_voice_end: Callable[[], None] | None = None,
        on_level: Callable[[float, float], None] | None = None,
    ) -> None:
        """Attach optional HUD callbacks for VAD onset, completion, and RMS audio levels."""
        self._on_voice_start = on_voice_start
        self._on_voice_end = on_voice_end
        self._on_level = on_level

    def add_voice_state_hook(self, callback: Callable[[bool], None]) -> None:
        """Register an additional VAD active/inactive listener without replacing HUD hooks."""
        self._voice_state_hooks.append(callback)

    def configure_streaming(
        self,
        *,
        on_stream_chunk: Callable[[str, bool], None] | None = None,
        on_stream_parts: Callable[[str, str, bool], None] | None = None,
        on_correction: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        correction_words: tuple[str, ...] | list[str] | None = None,
        stream_split: str = "sentence",
    ) -> None:
        """Attach optional streaming clause dispatch, soft corrections, and event logger."""
        self._on_stream_chunk = on_stream_chunk
        self._on_stream_parts = on_stream_parts
        self._on_correction = on_correction
        self._on_event = on_event
        self._stream_split = stream_split.strip().lower() or "sentence"
        if correction_words is not None:
            self._correction = BargeInDetector(correction_words, max_word_index=2)

    def _handle_signal(self, ev_type: str, event: dict[str, Any]) -> bool:
        if ev_type == "voice_start":
            if self._on_voice_start is not None:
                self._on_voice_start()
            for hook in self._voice_state_hooks:
                hook(True)
            return True
        if ev_type == "level":
            if self._on_level is not None:
                self._on_level(float(event.get("rms") or 0.0), float(event.get("vad") or 0.0))
            return True
        return False

    def _check_interrupts(self, raw: str) -> None:
        if self.barge_triggered:
            return
        word, hit = self.barge.check(raw)
        if hit:
            self.barge_triggered = True
            if self.on_barge is not None:
                self.on_barge(word)
            return
        if self._on_correction is not None:
            cword, chit = self._correction.check(raw)
            if chit:
                self._on_correction(cword)

    def _emit_chunk(self, e2e: str, raw: str, is_final: bool) -> None:
        if self._on_stream_parts is not None:
            self._on_stream_parts(e2e, raw, is_final)
            return
        if self._on_stream_chunk is not None:
            self._on_stream_chunk(format_dual_head_text(e2e, raw), is_final)

    def _handle_partial(self, e2e: str, raw: str = "", *, stable: str = "") -> None:
        has_stream = self._on_stream_chunk is not None or self._on_stream_parts is not None
        if self._stream_split == "final":
            if self.on_partial is not None:
                self.on_partial(e2e, "")
            return
        if self._stream_split == "committed":
            delta = self.stabilizer.commit_exact(stable) if stable else ""
            if self.on_partial is not None:
                self.on_partial(e2e, delta)
            if has_stream and delta and not is_noise_utterance(delta):
                self._emit_chunk(delta, delta, False)
            return
        is_clause = self._stream_split == "clause"
        delta = self.stabilizer.feed_partial(e2e, stable=stable, allow_conjunction=is_clause)
        if self.on_partial is not None:
            self.on_partial(e2e, delta)
        if has_stream and delta:
            parts = self._chunker.feed_delta_parts(
                delta, is_noise=is_noise_utterance, raw=raw, split_conjunctions=is_clause
            )
            if parts is not None:
                self._emit_chunk(parts[0], parts[1], False)

    def handle(self, event: dict[str, Any]) -> None:
        ev_type = str(event.get("type", ""))
        if self._on_event is not None:
            self._on_event(event)
        if self._handle_signal(ev_type, event):
            return
        raw = str(event.get("raw") or "")
        e2e = str(event.get("e2e") or "")
        stable = str(event.get("stable") or "")
        self._check_interrupts(raw)
        if ev_type == "partial" and not self.barge_triggered:
            self._handle_partial(e2e, raw, stable=stable)
        elif ev_type == "voice_end":
            self._handle_voice_end(e2e, raw)

    def _emit_final(self, text: str, *, raw_fallback: bool = False) -> None:
        if not text or is_noise_utterance(text):
            return
        if raw_fallback and (
            self._on_stream_chunk is not None or self._on_stream_parts is not None
        ):
            self._chunker.reset()
            self._emit_chunk(text, "", True)
        if self.on_utterance is not None:
            self.on_utterance(text)

    def _handle_voice_end(self, e2e: str, raw: str = "") -> None:
        tail = self.stabilizer.flush(e2e)
        full = resolve_utterance_text(e2e, raw) or tail.strip()
        self.barge.reset()
        self._correction.reset()
        was_barge, self.barge_triggered = self.barge_triggered, False
        if self._on_voice_end is not None:
            self._on_voice_end()
        for hook in self._voice_state_hooks:
            hook(False)
        if was_barge:
            self._chunker.reset()
            rem = strip_leading_stop_words(full, self.barge.stop_words)
            if len(rem.split()) >= 2:
                self._emit_final(rem, raw_fallback=True)
            return
        if not e2e.strip():
            self._emit_final(full, raw_fallback=True)
            return
        if self._on_stream_chunk is not None or self._on_stream_parts is not None:
            if self._stream_split == "final":
                self._chunker.reset()
                if not is_noise_utterance(full):
                    self._emit_chunk(full, raw, True)
            else:
                parts = self._chunker.flush_parts(tail, is_noise=is_noise_utterance, raw=raw)
                if parts is not None:
                    self._emit_chunk(parts[0], parts[1], True)
        self._emit_final(full)
