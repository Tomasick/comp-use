"""Fallback streaming RIL normalizer for unconstrained (`--no-grammar`) model outputs."""

from __future__ import annotations

import re

OPEN_BRACKETS = "「『《〈"
CLOSE_BRACKETS = "」』》〉"
EVENTS = (
    "click",
    "right",
    "middle",
    "double",
    "triple",
    "move",
    "drag",
    "scroll",
    "key",
    "keydown",
    "keyup",
    "mousedown",
    "mouseup",
    "type",
    "answer",
    "pause",
    "noop",
    "done",
    "fail",
)
LOOK_EVENTS = ("noop", "pause", "wait")
ENDINGS = ("done", "fail", "answer")

_KNOWN_EVENTS = frozenset(EVENTS)
_ALL_HEADS = frozenset(EVENTS + LOOK_EVENTS)
_EVENT_HEAD_RE = re.compile(r"[ \t]*([a-z]*)(!?)")
_FULL_HEAD_RE = re.compile(r"\s*([A-Za-z_]*)(!?)")
_MARK_RE = re.compile(r"(?:[^\w\s\"«]{1,3}[ \t]*)?")


class ProgramNormalizer:
    """Monotonic streaming normalizer wrapping a single RIL program in « »."""

    def __init__(self, answer: str, finished: bool, single_event: bool) -> None:
        self._answer = answer
        self._finished = finished
        self._single_event = single_event
        self._out: list[str] = []
        self._inside = ""
        self._quoted = False
        self._line = True
        self._pos = 0
        self._forgot = False
        self._slashed = False
        self._marks = 0
        self._begins = False
        self._first = False
        self._last = False

    def _starts_event(self, rest: str) -> bool | None:
        match = _EVENT_HEAD_RE.match(rest)
        if not match:
            return False
        name, bang = match.group(1), match.group(2)
        if bang:
            return name in _KNOWN_EVENTS
        if (
            not self._finished
            and match.end() == len(rest)
            and any(e.startswith(name) for e in _KNOWN_EVENTS)
        ):
            return None
        return False

    def _step_event_head(self) -> bool | None:
        match = _FULL_HEAD_RE.match(self._answer[self._pos :])
        if not match:
            return False
        name, bang = match.group(1), match.group(2)
        whole = bool(bang) or self._pos + match.end() < len(self._answer)
        if not whole and not self._finished:
            return None
        self._begins = False
        if self._inside == "<" and not self._first and not (bang and name in _ALL_HEADS):
            self._out.append("»")
            return True
        if name in LOOK_EVENTS and whole:
            self._out.append("noop!»" if self._first else "»")
            return True
        if not self._first:
            self._out.append(">")
        self._first = False
        self._last = bool(name) and whole and not (bang and name in _KNOWN_EVENTS)
        self._out.append(self._answer[self._pos : self._pos + match.end()])
        self._pos += match.end()
        return False

    def _step_outside(self, ch: str) -> bool:
        if ch == "«":
            self._inside = "«"
            self._begins = self._first = True
            self._out.append(ch)
            self._pos += 1
            return False
        if ch in OPEN_BRACKETS or (self._line and not ch.isspace()):
            mark_match = _MARK_RE.match(self._answer[self._pos :]) if self._line else None
            mark = mark_match.group(0) if mark_match else ch
            hit = self._starts_event(self._answer[self._pos + len(mark) :])
            if hit is None:
                return True
            if hit:
                self._inside = "«" if ch in OPEN_BRACKETS else ("<" if mark else "-")
                self._begins = self._first = True
                self._out.append("«")
                self._pos += len(mark)
                return False
        self._line = ch == "\n" or (self._line and ch.isspace())
        self._out.append(ch)
        self._pos += 1
        return False

    def _step_quoted_escape(self) -> bool:
        if self._pos + 1 == len(self._answer) and not self._finished:
            return True
        nxt = self._answer[self._pos + 1 : self._pos + 2]
        if self._slashed and nxt == '"':
            self._out.append('"')
            self._quoted = self._slashed = False
        else:
            self._out.append(self._answer[self._pos : self._pos + 2])
        self._pos += 2
        return False

    def _step_quoted_close_guillemet(self) -> str:
        nxt = self._answer[self._pos + 1 : self._pos + 2]
        if not self._marks and self._pos + 1 == len(self._answer) and not self._finished:
            return "hold"
        if self._marks or nxt not in ("", ">", "\n", "«", "<"):
            self._marks = max(0, self._marks - 1)
            self._out.append("\\u00bb")
            self._pos += 1
            return "continue"
        self._out.append('"»')
        return "end"

    def _step_quoted(self, ch: str) -> str:
        if ch == "\\":
            return "hold" if self._step_quoted_escape() else "continue"
        if ch == "«":
            self._marks += 1
            self._out.append("\\u00ab")
            self._pos += 1
            return "continue"
        if ch == "»":
            return self._step_quoted_close_guillemet()
        if ch == ">":
            hit = self._starts_event(self._answer[self._pos + 1 :])
            if hit is None:
                return "hold"
            if hit:
                self._out.append('"')
                self._quoted = False
                self._forgot = True
                return "continue"
        self._quoted = ch != '"'
        self._out.append(ch)
        self._pos += 1
        return "continue"

    def _step_unquoted_backslash(self) -> bool:
        if self._pos + 1 == len(self._answer) and not self._finished:
            return True
        if self._pos + 1 < len(self._answer):
            self._out.append('"')
            self._quoted = self._slashed = True
            self._marks = 0
            self._pos += 2
        else:
            self._pos += 1
        return False

    def _is_unquoted_terminator(self, ch: str) -> bool:
        if ch == "»" or ch in CLOSE_BRACKETS:
            return True
        if self._inside in ("-", "<") and ch == "\n":
            return True
        return self._inside == "<" and ch in "<]}`›"

    def _step_unquoted(self, ch: str) -> bool:
        nxt = self._answer[self._pos + 1 : self._pos + 2]
        prev = self._answer[self._pos - 1] if self._pos > 0 else ""
        if ch == "\\" and (self._pos + 1 == len(self._answer) or nxt == '"'):
            return self._step_unquoted_backslash()
        if ch == '"':
            if not (self._forgot and prev and prev not in "!,"):
                self._quoted = True
                self._marks = 0
                self._out.append(ch)
            self._pos += 1
            return False
        if ch == "!" and prev and (prev.isdigit() or prev in '")'):
            self._pos += 1
            return False
        if ch == ">" and not (self._last or self._single_event):
            self._begins = True
            self._pos += 1
            return False
        if ch == ">" or self._is_unquoted_terminator(ch):
            self._out.append("»")
            return True
        self._out.append(ch)
        self._pos += 1
        return False

    def _dispatch_step(self, ch: str) -> str:
        if self._inside and not self._quoted and self._begins:
            head = self._step_event_head()
            return "break" if head is None else ("return" if head else "continue")
        if not self._inside:
            return "break" if self._step_outside(ch) else "continue"
        if self._quoted:
            status = self._step_quoted(ch)
            return "return" if status == "end" else ("break" if status == "hold" else "continue")
        return "return" if self._step_unquoted(ch) else "continue"

    def run(self) -> tuple[str, bool]:
        while self._pos < len(self._answer):
            action = self._dispatch_step(self._answer[self._pos])
            if action == "return":
                return "".join(self._out), True
            if action == "break":
                break
        suffix = ('"' if self._quoted else "") + "»"
        if self._finished and self._inside and not self._first:
            return "".join(self._out) + suffix, False
        return "".join(self._out), False
