"""Suffix repetition-loop detection and KV-cache-safe sanitization (Layer 0).

No arbitrary length limit is enforced: long, meaningful `type!` text passes untouched.
Only periodic or digit-drifting degenerate loops in the trailing window are flagged.
"""

from __future__ import annotations

import re

_WINDOW_CHARS = 512
_MAX_PERIOD = 160
_MAX_DRIFT_PERIOD = 32
_MIN_WINDOW = 48
_DIGITS_RE = re.compile(r"\d")


def _z_array(text: str) -> list[int]:
    n = len(text)
    z = [0] * n
    left = right = 0
    for i in range(1, n):
        if i <= right:
            z[i] = min(right - i + 1, z[i - left])
        while i + z[i] < n and text[z[i]] == text[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > right:
            left, right = i, i + z[i] - 1
    return z


def _meets_threshold(period: int, count: int, *, normalized: bool) -> bool:
    run_len = period * count
    if normalized:
        return count >= 6 and run_len >= 64
    if period >= 4:
        return count >= 5 and run_len >= 48
    if period >= 2:
        return count >= 20 and run_len >= 48
    return count >= 48


def _find_suffix_repeat(
    text: str, *, min_period: int, max_period: int, normalized: bool
) -> tuple[int, int, int] | None:
    rev = text[::-1]
    z = _z_array(rev)
    limit = min(max_period, len(rev) // 2)
    for period in range(min_period, limit + 1):
        if z[period] < period:
            continue
        run_len = period + z[period]
        count = run_len // period
        if _meets_threshold(period, count, normalized=normalized):
            return period, count, run_len
    return None


def _strip_trailing_close(text: str) -> str:
    if text.endswith('"»'):
        return text[:-2]
    if text.endswith("»"):
        return text[:-1]
    return text


def detect_repetition_loop(text: str) -> tuple[int, str] | None:
    """Detect a trailing exact or digit-drifting repetition loop.

    Returns `(cut_idx, detail)` pointing to the start of the repeating run in `text`,
    or `None` when the text is non-repetitive.
    """
    core = _strip_trailing_close(text)
    if len(core) < _MIN_WINDOW:
        return None
    window = core[-_WINDOW_CHARS:]
    offset = len(core) - len(window)

    exact = _find_suffix_repeat(window, min_period=1, max_period=_MAX_PERIOD, normalized=False)
    if exact is not None:
        period, count, run_len = exact
        return offset + len(window) - run_len, f"period={period}x{count}"

    norm_win = _DIGITS_RE.sub("0", window)
    drifting = _find_suffix_repeat(
        norm_win, min_period=6, max_period=_MAX_DRIFT_PERIOD, normalized=True
    )
    if drifting is not None:
        period, count, run_len = drifting
        return offset + len(window) - run_len, f"drift={period}x{count}"
    return None


def _trim_odd_backslashes(body: str) -> str:
    stripped = body.rstrip("\\")
    if (len(body) - len(stripped)) % 2 == 1:
        return body[:-1]
    return body


def sanitize_loop_reply(reply: str, *, finish_reason: str | None = None) -> tuple[str, str | None]:
    """Return `(sanitized_reply, error)` if a repetition loop is detected, else `(reply, None)`.

    Long meaningful replies with `finish_reason="length"` are returned unchanged.
    """
    del finish_reason
    found = detect_repetition_loop(reply)
    if found is None:
        return reply, None
    cut_idx, detail = found
    prefix = reply[:cut_idx]
    err = f"repetition loop aborted ({detail}); repeated tail omitted from history"
    if prefix.startswith('«type!"'):
        body = _trim_odd_backslashes(prefix[len('«type!"') :])
        if body.strip():
            return f'«type!"{body}"»', err
    return "«noop!»", err
