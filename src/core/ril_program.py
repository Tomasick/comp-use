"""Streaming RIL program extractor and closing classifier (Layer 0)."""

from __future__ import annotations

import re
from typing import Literal

from core.ril_normalize import ENDINGS, EVENTS, LOOK_EVENTS, ProgramNormalizer
from core.ril_reader import RilReader
from core.types import RilEvent

_ALL_HEADS = frozenset(EVENTS + LOOK_EVENTS)
_CLOSING_CMD_RE = re.compile(r"[A-Za-z_]{2,}![\w\"'(+-]|\b(" + "|".join(_ALL_HEADS) + r")!")
_CLOSING_DONE_RE = re.compile(r"\bdone!\W*$")
_STRICT_CLOSED_RE = re.compile(
    r'^«(?!(?:pause|wait|noop)!)([a-z]+!(?:[^"\\«»>]|"(?:[^"\\«»]|\\.)*")*)»'
)
_STRICT_OPEN_RE = re.compile(
    r'^«(?!(?:pause|wait|noop)!)([a-z]+!(?:[^"\\«»>]|"(?:[^"\\«»]|\\.)*"?)*)$'
)


def _fast_extract_strict(answer: str, finished: bool) -> tuple[str, bool] | None:
    """Linear fast-path for GBNF-constrained single-event `«...»` responses."""
    if not answer.startswith("«"):
        return None
    if match := _STRICT_CLOSED_RE.match(answer):
        return match.group(0), True
    if not finished and _STRICT_OPEN_RE.match(answer):
        return answer, False
    return None


def extract_program(
    answer: str,
    finished: bool,
    *,
    single_event: bool = True,
    strict_grammar: bool = False,
) -> tuple[str, bool]:
    """Normalize streaming model output into a `«...»` RIL program.

    Returns `(normalized_text, program_closed)`. Safe to call repeatedly as `answer` grows:
    any prefix emitted on an earlier call is never rewritten.
    """
    if single_event and strict_grammar:
        fast = _fast_extract_strict(answer, finished)
        if fast is not None:
            return fast
    return ProgramNormalizer(answer, finished, single_event).run()


def classify_closing(answer: str) -> Literal["", "done", "sentence"]:
    """Classify an answer without a `«` program as `'done'`, `'sentence'`, or `''`."""
    if "«" in answer or not answer.strip():
        return ""
    if _CLOSING_DONE_RE.search(answer):
        return "done"
    return "" if _CLOSING_CMD_RE.search(answer) else "sentence"


def extract_ending(text: str) -> tuple[str, str] | None:
    """Return `(event_name, message)` when the last non-note RIL event is terminal."""
    last: RilEvent | None = None
    for step in RilReader().feed(text):
        if isinstance(step, RilEvent) and step.name != "note":
            last = step
    if last is not None and last.name in ENDINGS:
        return last.name, (last.args[0] if last.args else "")
    return None
