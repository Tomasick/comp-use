"""Sanitizer stripping leaked RIL/control suffixes from `type!"..."` payloads (Layer 0)."""

from __future__ import annotations

import contextlib
import re

_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
_RIL_EVENTS = (
    "click|right|middle|double|triple|move|drag|scroll|"
    "key|keydown|keyup|mousedown|mouseup|type|answer|pause|wait|noop|done|fail|note"
)
_CONTROL_TAG = (
    r"</?(?:think|tool_call|tool_response|assistant|system|user|function_call"
    r"|ctrl[^>\n\r]{0,16})>|<\|[a-zA-Z0-9_]+\|>"
)
_MARKER = (
    rf"(?:{_CONTROL_TAG}|(?<=\\u00[aAbB][bB])(?:{_RIL_EVENTS})!"
    rf"|(?<![A-Za-z0-9_])(?:{_RIL_EVENTS})!)"
)
_GLUE = r"(?:[\s+›>;”'\[\]\)\(,]|\breturn\b|\benter\b|\\u00[aAbB][bB])"
_LEAK_WITH_QUOTE_RE = re.compile(rf'(?<!\\)(?:\\\\)*(\\")' rf"{_GLUE}*" rf"{_MARKER}.*$", re.DOTALL)
_LEAK_BARE_RE = re.compile(
    rf"(?:[›;]|(?<!<)>(?!>))\s*(?:{_RIL_EVENTS})!.*$|(?:{_CONTROL_TAG}).*$",
    re.DOTALL,
)
_ESCAPED_QUOTE_RE = re.compile(r'(?<!\\)(?:\\\\)*(\\")')
_ODD_QUOTE_DELIMS = frozenset("›»”」』》〉>;<")
_BRACKET_PAIRS = {"」": "「", "』": "『", "》": "《", "〉": "〈", "›": "‹"}
_TYPED_REPLY_RE = re.compile(r'^«type!"((?:[^"\\]|\\.)*)"(.*)$', re.DOTALL)


def decode_ril_string(raw: str) -> str:
    """Decode JSON-like RIL escape sequences (`\\\"`, `\\\\`, `\\n`, `\\t`, `\\r`, `\\uXXXX`)."""
    out: list[str] = []
    idx = 0
    length = len(raw)
    while idx < length:
        ch = raw[idx]
        if ch != "\\" or idx + 1 >= length:
            out.append(ch)
            idx += 1
            continue
        nxt = raw[idx + 1]
        if nxt == "u" and idx + 6 <= length:
            with contextlib.suppress(ValueError):
                out.append(chr(int(raw[idx + 2 : idx + 6], 16)))
            idx += 6
            continue
        out.append(_SIMPLE_ESCAPES.get(nxt, nxt))
        idx += 2
    return "".join(out)


def _cut_unpaired_quote_tail(raw_body: str) -> int | None:
    """Return cut offset when an unpaired trailing `\\\"` marks a GBNF closing-quote desync."""
    quotes = [m.start(1) for m in _ESCAPED_QUOTE_RE.finditer(raw_body)]
    if len(quotes) % 2 == 0:
        return None
    last_q = quotes[-1]
    tail = raw_body[last_q + 2 :]
    tail_s = tail.lstrip()
    prev_ch = raw_body[last_q - 1] if last_q > 0 else ""
    if (not tail and prev_ch and not (prev_ch.isdigit() or prev_ch.isspace())) or (
        tail_s and tail_s[0] in _ODD_QUOTE_DELIMS
    ):
        return last_q
    return None


def sanitize_typed_raw_body(raw_body: str) -> tuple[str, str | None]:
    """Strip a leaked trailing RIL/control suffix from a raw escaped `type!` string body.

    Returns `(clean_raw_body, stripped_tail)` where `stripped_tail` is `None` if clean.
    """
    match = _LEAK_WITH_QUOTE_RE.search(raw_body)
    if match is not None:
        cut = match.start(1)
        return raw_body[:cut], raw_body[cut:]
    odd_cut = _cut_unpaired_quote_tail(raw_body)
    if odd_cut is not None:
        return raw_body[:odd_cut], raw_body[odd_cut:]
    bare_match = _LEAK_BARE_RE.search(raw_body)
    if bare_match is not None:
        cut = bare_match.start()
        return raw_body[:cut], raw_body[cut:]
    if raw_body and raw_body[-1] in _BRACKET_PAIRS and _BRACKET_PAIRS[raw_body[-1]] not in raw_body:
        return raw_body[:-1], raw_body[-1]
    return raw_body, None


def sanitize_typed_reply(reply: str) -> tuple[str, str | None]:
    """Return `(clean_reply, stripped_tail)` when a `«type!"..."»` reply contains a leak."""
    match = _TYPED_REPLY_RE.match(reply)
    if match is None:
        return reply, None
    clean_raw, stripped = sanitize_typed_raw_body(match.group(1))
    if stripped is None:
        return reply, None
    if not clean_raw.strip():
        return "«noop!»", stripped
    return f'«type!"{clean_raw}"{match.group(2)}', stripped
