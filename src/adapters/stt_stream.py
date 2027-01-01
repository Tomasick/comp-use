"""Streaming clause chunker and CLOCK_MONOTONIC JSONL logger for CPU STT."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from adapters.stt_text import CLAUSE_CONJUNCTIONS, norm_word

SENTENCE_PUNCT = ".!?"
DEFAULT_CORRECTION_WORDS = ("нет", "подожди", "погоди", "куда", "no", "wait", "hold")
RESET_PHRASES = frozenset(
    {"новая сессия", "сброс сессии", "сбросить контекст", "new session", "reset session"}
)
CONFIRM_ANCHORS = frozenset(
    {
        "да",
        "так",
        "точно",
        "верно",
        "хорошо",
        "отлично",
        "супер",
        "круто",
        "классно",
        "норм",
        "нормально",
        "молодец",
        "ок",
        "окей",
        "okay",
        "ok",
        "sure",
        "nice",
        "good",
        "perfect",
        "yes",
        "yeah",
        "yep",
        "right",
        "great",
        "awesome",
        "thanks",
        "done",
        "enough",
        "всё",
        "все",
        "готово",
        "пойдет",
        "пойдёт",
        "достаточно",
        "спасибо",
    }
)
CONFIRM_MODIFIERS = frozenset(
    {
        "о",
        "а",
        "ага",
        "угу",
        "вот",
        "ну",
        "прям",
        "прямо",
        "именно",
        "очень",
        "всё",
        "все",
        "oh",
        "uh",
        "well",
        "just",
        "very",
        "all",
        "that",
    }
)
CORRECTION_ANCHORS = frozenset(DEFAULT_CORRECTION_WORDS)
CORRECTION_ONLY_WORDS = frozenset(
    {
        "нет",
        "не",
        "подожди",
        "погоди",
        "куда",
        "туда",
        "так",
        "стой",
        "ну",
        "эй",
        "о",
        "а",
        "э",
        "вот",
        "блин",
        "no",
        "nope",
        "wait",
        "hold",
        "on",
        "hey",
        "not",
        "there",
        "where",
    }
)


def classify_speech_intent(text: str) -> str:
    """Classify spoken chunk as `reset`, `confirm`, `correction_pause`, or `command`."""
    tokens = [w.lower().strip(".,!?;:\"'()[]{}«»—-") for w in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return "correction_pause"
    if " ".join(tokens) in RESET_PHRASES:
        return "reset"
    if any(t in CONFIRM_ANCHORS for t in tokens) and all(
        t in CONFIRM_ANCHORS or t in CONFIRM_MODIFIERS for t in tokens
    ):
        return "confirm"
    if any(t in CORRECTION_ANCHORS for t in tokens) and all(
        t in CORRECTION_ONLY_WORDS for t in tokens
    ):
        return "correction_pause"
    return "command"


def _norm_head(text: str) -> str:
    spaced = text.replace("-", " ").replace("—", " ").replace("–", " ")
    cleaned = " ".join(w.lower().strip(".,!?;:\"'()[]{}«»") for w in spaced.split())
    return " ".join(cleaned.replace("ё", "е").split())


def format_dual_head_text(e2e: str, raw: str) -> str:
    """Return e2e text, appending raw phonetic head only when the two heads differ."""
    e2e_clean = e2e.strip()
    raw_clean = raw.strip()
    if not raw_clean:
        return e2e_clean
    if not e2e_clean:
        return raw_clean
    if _norm_head(e2e_clean) == _norm_head(raw_clean):
        return e2e_clean
    return f"{e2e_clean} (raw: {raw_clean})"


def _mono_ns() -> int:
    return time.monotonic_ns()


class ClauseChunker:
    """Groups confirmed `Stabilizer` word deltas into clean sentence-bounded speech chunks."""

    def __init__(self) -> None:
        self._buf: list[str] = []
        self._raw_offset: int = 0

    def reset(self) -> None:
        """Clear pending words for a new utterance."""
        self._buf.clear()
        self._raw_offset = 0

    def _slice_raw(self, raw: str, *, limit: int | None = None) -> str:
        raw_words = raw.split()
        end = len(raw_words) if limit is None else min(len(raw_words), self._raw_offset + limit)
        raw_slice = " ".join(raw_words[self._raw_offset : end])
        self._raw_offset = end
        return raw_slice

    def feed_delta_parts(
        self,
        delta: str,
        *,
        is_noise: Callable[[str], bool],
        raw: str = "",
        split_conjunctions: bool = False,
    ) -> tuple[str, str] | None:
        """Append confirmed words and emit `(e2e, raw)` on sentence end (or conjunction)."""
        words = delta.split()
        if not words:
            return None
        self._buf.extend(words)
        if split_conjunctions:
            for idx in range(2, len(self._buf)):
                if norm_word(self._buf[idx]) in CLAUSE_CONJUNCTIONS:
                    prefix = " ".join(self._buf[:idx])
                    if not is_noise(prefix):
                        del self._buf[:idx]
                        return prefix, self._slice_raw(raw, limit=idx)
        candidate = " ".join(self._buf)
        if is_noise(candidate):
            return None
        is_sentence_end = len(self._buf) >= 2 and self._buf[-1][-1] in SENTENCE_PUNCT
        if is_sentence_end:
            word_count = len(self._buf)
            self._buf.clear()
            return candidate, self._slice_raw(raw, limit=word_count)
        return None

    def flush_parts(
        self, tail: str, *, is_noise: Callable[[str], bool], raw: str = ""
    ) -> tuple[str, str] | None:
        """Emit remaining `(e2e, raw)` tail at `voice_end` and reset internal state."""
        words = tail.split()
        if words:
            self._buf.extend(words)
        candidate = " ".join(self._buf).strip()
        raw_slice = self._slice_raw(raw)
        self.reset()
        if not candidate or is_noise(candidate):
            return None
        return candidate, raw_slice

    def flush(self, tail: str, *, is_noise: Callable[[str], bool], raw: str = "") -> str | None:
        """Emit dual-head formatted tail at `voice_end` and reset internal state."""
        parts = self.flush_parts(tail, is_noise=is_noise, raw=raw)
        return format_dual_head_text(parts[0], parts[1]) if parts is not None else None


class SttLogger:
    """Thread-safe NDJSON timeline logger for CPU STT events and actions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._fp: TextIO | None = None
        self._utterance_start_ns: int | None = None
        self._last_utterance_start_ns: int | None = None

    def _write_locked(self, record: dict[str, Any]) -> None:
        if self._fp is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("a", encoding="utf-8")
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

    def log_event(self, event: dict[str, Any]) -> None:
        """Record one raw NDJSON event emitted by `stt/worker.py` with pipe latency."""
        recv_ns = _mono_ns()
        ev_type = str(event.get("type", ""))
        if ev_type == "level":
            return
        worker_ns = event.get("mono_ns")
        pipe_ms = round((recv_ns - int(worker_ns)) / 1e6, 2) if isinstance(worker_ns, int) else None
        with self._lock:
            if ev_type in ("speech_start", "voice_start"):
                self._utterance_start_ns = int(worker_ns) if isinstance(worker_ns, int) else recv_ns
            since_start_ms = (
                round((recv_ns - self._utterance_start_ns) / 1e6, 2)
                if self._utterance_start_ns is not None
                else None
            )
            self._write_locked(
                {
                    "type": ev_type,
                    "ts": event.get("ts"),
                    "recv_ns": recv_ns,
                    "pipe_ms": pipe_ms,
                    "since_start_ms": since_start_ms,
                    "infer_ms": event.get("infer_ms"),
                    "raw": event.get("raw"),
                    "e2e": event.get("e2e"),
                    **(
                        {
                            k: event[k]
                            for k in ("lang", "lid_prob", "eou_p", "open", "tail")
                            if k in event
                        }
                    ),
                }
            )
            if ev_type == "voice_end":
                self._last_utterance_start_ns = self._utterance_start_ns
                self._utterance_start_ns = None

    def log_action(
        self, kind: str, text: str, *, meta: dict[str, Any] | None = None
    ) -> float | None:
        """Record a dispatch/correction/barge-in action and return ms since speech start."""
        recv_ns = _mono_ns()
        with self._lock:
            ref_ns = (
                self._utterance_start_ns
                if self._utterance_start_ns is not None
                else self._last_utterance_start_ns
            )
            since_start_ms = round((recv_ns - ref_ns) / 1e6, 2) if ref_ns is not None else None
            payload: dict[str, Any] = {
                "type": "action",
                "kind": kind,
                "text": text,
                "recv_ns": recv_ns,
                "since_start_ms": since_start_ms,
            }
            if meta:
                payload.update(meta)
            self._write_locked(payload)
        return since_start_ms

    def close(self) -> None:
        """Close the underlying log file if open."""
        with self._lock:
            if self._fp is not None:
                self._fp.close()
                self._fp = None
