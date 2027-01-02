"""Normalization, Cyrillic-aware token estimation, and compression for `<think>` history."""

from __future__ import annotations

import re

from core.memory import estimate_tokens

__all__ = [
    "BASALT_WRAP_UP",
    "compress_reasoning",
    "compute_max_tokens",
    "estimate_tokens",
    "prepare_turn_reasoning",
    "strip_wrap_up",
]


def compute_max_tokens(effort: str, budget: int, *, suppress_thinking: bool = False) -> int:
    """Compute response `max_tokens` headroom for the active effort and reasoning budget."""
    if effort == "off" or suppress_thinking:
        return 256
    if budget > 0:
        return max(1024, budget + 256)
    return 2048 if effort == "high" else 1024


BASALT_WRAP_UP = "I have thought about this long enough; time to give my answer."
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def strip_wrap_up(text: str) -> str:
    """Remove Basalt's trailing budget-limit wrap-up sentence and outer whitespace."""
    cleaned = text.strip()
    if cleaned.endswith(BASALT_WRAP_UP):
        cleaned = cleaned[: -len(BASALT_WRAP_UP)].rstrip()
    return cleaned


def _truncate_words(text: str, limit: int) -> str:
    """Truncate `text` to at most `limit` characters on a word boundary with trailing ellipsis."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[:limit]
    head = text[: limit - 1].rstrip()
    cut = head.rfind(" ")
    if cut >= max(1, (limit - 1) // 2):
        head = head[:cut].rstrip()
    return f"{head}…"


def _join_ends(first: str, last: str, max_chars: int) -> str:
    combined = f"{first} … {last}"
    if len(combined) <= max_chars:
        return combined
    budget = max_chars - 3  # reserve " … "
    if budget < 4:
        return _truncate_words(first, max_chars)
    first_limit = budget // 2
    last_limit = budget - first_limit
    if len(first) <= first_limit:
        return f"{first} … {_truncate_words(last, budget - len(first))}"
    if len(last) <= last_limit:
        return f"{_truncate_words(first, budget - len(last))} … {last}"
    return f"{_truncate_words(first, first_limit)} … {_truncate_words(last, last_limit)}"


def compress_reasoning(text: str, *, max_chars: int = 180) -> str:
    """Deterministically compress reasoning to first + last sentence within `max_chars`."""
    cleaned = _WHITESPACE_RE.sub(" ", strip_wrap_up(text)).strip()
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned
    parts = [part for part in _SENTENCE_SPLIT_RE.split(cleaned) if part]
    if len(parts) < 2 or parts[0] == parts[-1]:
        return _truncate_words(cleaned, max_chars)
    return _join_ends(parts[0], parts[-1], max_chars)


def prepare_turn_reasoning(raw_reasoning: str, actual_tokens: int | None) -> tuple[str, int]:
    """Return `(reasoning, token_count)` preserving normal reasoning for KV-cache reuse.

    Budget-truncated reasoning containing `BASALT_WRAP_UP` is dropped at commit time so it
    cannot poison subsequent turns; the KV prefix up through the user message and its image
    stays intact, re-prefilling only the short assistant action of the current turn.
    """
    cleaned = raw_reasoning.strip()
    if not cleaned or BASALT_WRAP_UP in cleaned:
        return "", 0
    if actual_tokens is not None and actual_tokens > 0:
        return cleaned, actual_tokens
    return cleaned, estimate_tokens(cleaned)
