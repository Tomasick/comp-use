"""Pure text helpers for streaming STT: stabilization, barge-in matching, and noise filtering."""

from __future__ import annotations

import itertools

PUNCT_STRIP = ".,!?;:\"'()[]{}«»—-"
DEFAULT_STOP_WORDS = ("стоп", "stop", "отмена", "cancel", "хватит", "стой", "abort")
_STOP_PREPOSITIONS = frozenset({"на", "on", "to"})
VALID_STREAM_SPLITS = frozenset({"final", "committed", "sentence", "clause", "semantic"})
CLAUSE_CONJUNCTIONS = frozenset(
    {
        "и",
        "а",
        "затем",
        "потом",
        "после",
        "дальше",
        "теперь",
        "ещё",
        "еще",
        "плюс",
        "and",
        "then",
        "also",
        "now",
    }
)
# fmt: off
NOISE_FILLERS = frozenset({
    "о", "а", "э", "м", "хм", "мм", "эм", "ээ", "аа", "оо", "угу", "ага", "мгм", "угум",
    "oh", "ohh", "uh", "um", "hmm", "hm", "ah", "eh", "mm", "er",
    "mm-hmm", "mmhmm", "mhm", "uh-huh", "uhhuh", "uh-uh", "uhuh",
})
# fmt: on


def norm_word(word: str) -> str:
    """Lowercase and strip surrounding punctuation from one word."""
    return word.lower().strip(PUNCT_STRIP)


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    limit = min(len(a), len(b))
    for i in range(limit):
        if norm_word(a[i]) != norm_word(b[i]):
            return i
    return limit


class Stabilizer:
    """Converts mutable streaming `e2e` partials into append-only confirmed word deltas."""

    def __init__(self) -> None:
        self.committed: list[str] = []
        self.prev: list[str] = []

    def feed_partial(self, e2e: str, *, stable: str = "", allow_conjunction: bool = False) -> str:
        words = e2e.split()
        if not words:
            return ""
        lcp = _common_prefix_len(self.prev, words)
        self.prev = words
        stable_len = min(lcp, max(0, len(words) - 1))
        if stable:
            stable_words = stable.split()
            prefix_match = _common_prefix_len(words, stable_words)
            stable_len = max(stable_len, prefix_match)
        if (
            allow_conjunction
            and len(words) >= 3
            and norm_word(words[-1]) in CLAUSE_CONJUNCTIONS
            and lcp >= len(words) - 1
        ):
            stable_len = len(words)
        if stable_len <= len(self.committed):
            return ""
        delta = words[len(self.committed) : stable_len]
        self.committed.extend(delta)
        return " ".join(delta)

    def commit_exact(self, stable: str) -> str:
        """Commit only immutable words reported by the worker (never mutable partials)."""
        words = stable.split()
        if len(words) <= len(self.committed):
            return ""
        delta = words[len(self.committed) :]
        self.committed.extend(delta)
        return " ".join(delta)

    def flush(self, e2e: str) -> str:
        words = e2e.split()
        skip = min(len(self.committed), len(words))
        tail = " ".join(words[skip:]) if skip < len(words) else ""
        self.committed = []
        self.prev = []
        return tail


class BargeInDetector:
    """Matches stop-words on the low-latency `raw` STT head once per utterance."""

    def __init__(
        self,
        stop_words: tuple[str, ...] | list[str] | None = None,
        *,
        max_word_index: int | None = None,
    ) -> None:
        self.stop_words = frozenset(norm_word(w) for w in (stop_words or DEFAULT_STOP_WORDS))
        self.max_word_index = max_word_index
        self.seen_words = 0
        self._triggered = False

    def check(self, raw: str) -> tuple[str, bool]:
        if self._triggered:
            return "", False
        words = raw.split()
        if len(words) <= self.seen_words:
            return "", False
        end = len(words) if self.max_word_index is None else min(len(words), self.max_word_index)
        for idx in range(self.seen_words, end):
            normed = norm_word(words[idx])
            if normed in self.stop_words:
                prev_word = norm_word(words[idx - 1]) if idx > 0 else ""
                if prev_word in _STOP_PREPOSITIONS:
                    continue
                self.seen_words = len(words)
                self._triggered = True
                return normed, True
        self.seen_words = len(words)
        return "", False

    def reset(self) -> None:
        self.seen_words = 0
        self._triggered = False


def _collapse_repeats(word: str) -> str:
    return "".join(ch for ch, _ in itertools.groupby(word))


def is_noise_utterance(text: str) -> bool:
    """Return True if text is empty, a single-char fragment, or only filler sounds."""
    words = text.split()
    if not words:
        return True
    meaningful = 0
    for raw in words:
        word = norm_word(raw)
        squashed = _collapse_repeats(word)
        if not word or word in NOISE_FILLERS or squashed in NOISE_FILLERS:
            continue
        if len(squashed) <= 1 and len(words) == 1:
            return True
        meaningful += 1
    return meaningful == 0


def resolve_utterance_text(e2e: str, raw: str) -> str:
    """Return `e2e.strip()`, falling back to `raw.strip()` when the E2E head is empty."""
    e2e_clean = e2e.strip()
    return e2e_clean if e2e_clean else raw.strip()


def strip_leading_stop_words(text: str, stop_words: frozenset[str]) -> str:
    """Strip leading stop-words and separator punctuation from a barge-in utterance."""
    words = text.split()
    idx = 0
    while idx < len(words) and norm_word(words[idx]) in stop_words:
        idx += 1
    if idx == 0:
        return text.strip()
    return " ".join(words[idx:]).lstrip(".,!?;:—- ").strip()
