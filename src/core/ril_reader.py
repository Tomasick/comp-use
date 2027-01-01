"""Streaming RIL parser and step validator (clean Layer 0 port)."""

from __future__ import annotations

import math

from core.ril_keys import MODIFIERS, is_valid_key
from core.ril_sanitize import decode_ril_string, sanitize_typed_raw_body
from core.types import RilBad, RilEvent, RilStep, RilText

_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
_FIXED_POINT_EVENTS = {"middle": 2, "double": 2, "triple": 2, "move": 2, "drag": 4}
_OPT_POINT_EVENTS = frozenset({"click", "right", "mousedown", "mouseup"})
_KEY_REQUIRED_EVENTS = frozenset({"key", "keydown"})
_PASSTHROUGH_EVENTS = frozenset({"answer", "pause", "noop", "done", "fail", "note"})


class RilReader:
    """Incremental parser emitting `RilEvent`, `RilText`, and `RilBad` as text arrives."""

    def __init__(self) -> None:
        self._state = "outside"
        self._name = ""
        self._args: list[str] = []
        self._word = ""
        self._keys: list[str] = []
        self._in_keys = False
        self._escape = ""
        self._out: list[RilStep] = []
        self._run = ""
        self._raw_run = ""
        self._handlers = {
            "outside": self._on_outside,
            "name": self._on_name,
            "args": self._on_args,
            "quoted": self._on_quoted,
            "typed": self._on_typed,
            "after": self._on_after,
            "broken": self._on_broken,
        }

    def feed(self, chunk: str) -> list[RilStep]:
        """Consume the next text fragment and return newly completed steps."""
        self._out = []
        for ch in chunk:
            self._handlers[self._state](ch)
        return self._out

    def _end_word(self) -> None:
        token = self._word.strip(" \t")
        self._word = ""
        if token:
            target = self._keys if self._in_keys else self._args
            target.append(token)

    def _end_event(self) -> None:
        self._end_word()
        name = self._name.strip()
        if self._state != "after" and name:
            self._out.append(RilEvent(name=name, args=tuple(self._args), held=tuple(self._keys)))
        self._name = ""
        self._args = []
        self._keys = []
        self._in_keys = False

    def _fail(self, ch: str) -> None:
        self._out.append(RilBad(self._name + ch))
        self._name = ""
        self._args = []
        self._keys = []
        self._word = ""
        self._run = ""
        self._raw_run = ""
        self._in_keys = False
        self._state = "outside" if ch == "»" else "broken"

    def _decode_string_char(self, ch: str) -> tuple[str | None, bool]:
        if not self._escape:
            if ch == "\\":
                self._escape = "\\"
                return None, False
            return (None, True) if ch == '"' else (ch, False)
        self._escape += ch
        if len(self._escape) == 2:
            if ch == "u":
                return None, False
            decoded = _SIMPLE_ESCAPES.get(ch, ch)
            self._escape = ""
            return decoded, False
        if len(self._escape) == 6:
            try:
                decoded = chr(int(self._escape[2:], 16))
            except ValueError:
                decoded = ""
            self._escape = ""
            return decoded, False
        return None, False

    def _on_outside(self, ch: str) -> None:
        if ch == "«":
            self._state = "name"

    def _on_name(self, ch: str) -> None:
        if ch == "!":
            self._state = "args"
            self._name = self._name.strip()
        elif ch == "»":
            if self._name.strip():
                self._out.append(RilBad(self._name))
            self._name = ""
            self._state = "outside"
        elif ch.isalpha() or ch == "_" or ch.isspace():
            self._name += ch
        else:
            self._fail(ch)

    def _on_args(self, ch: str) -> None:
        if ch == '"':
            self._state = "typed" if self._name == "type" else "quoted"
            self._word = "" if self._state == "quoted" else self._word
            return
        if ch == ",":
            self._end_word()
            return
        if ch in ("(", ")"):
            self._end_word()
            self._in_keys = ch == "("
            return
        if ch in (">", ";", "»"):
            self._end_event()
            self._state = "name" if ch in (">", ";") else "outside"
            return
        self._word += ch

    def _on_quoted(self, ch: str) -> None:
        decoded, done = self._decode_string_char(ch)
        if decoded:
            self._word += decoded
        if done:
            target = self._keys if self._in_keys else self._args
            target.append(self._word)
            self._word = ""
            self._state = "args"

    def _on_typed(self, ch: str) -> None:
        decoded, done = self._decode_string_char(ch)
        if not done:
            self._raw_run += ch
            if decoded:
                self._run += decoded
            return
        raw_body, decoded_body = self._raw_run, self._run
        self._raw_run = ""
        self._run = ""
        clean_raw, stripped = sanitize_typed_raw_body(raw_body)
        if stripped is not None:
            cleaned = decode_ril_string(clean_raw)
            self._out.append(RilText(cleaned) if cleaned else RilBad(raw_body))
        elif decoded_body:
            self._out.append(RilText(decoded_body))
        self._state = "after"

    def _on_after(self, ch: str) -> None:
        if ch in (">", ";"):
            self._end_event()
            self._state = "name"
        elif ch == "»":
            self._end_event()
            self._state = "outside"
        elif not ch.isspace():
            self._fail(ch)

    def _on_broken(self, ch: str) -> None:
        if ch == "»":
            self._state = "outside"


def _parse_num(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) and abs(value) < 1e5 else None


def _check_numbers(name: str, args: tuple[str, ...], count: int, label: str) -> str | None:
    if len(args) == count and all(_parse_num(a) is not None for a in args):
        return None
    bad = next((a for a in args if _parse_num(a) is None), None)
    detail = f': "{bad}" is not a number' if bad is not None else ""
    return f"{name}!{','.join(args)} is not valid{detail}, {name} takes {label}"


def _check_keys(name: str, args: tuple[str, ...]) -> str | None:
    if name in _KEY_REQUIRED_EVENTS and not args:
        return f"{name} needs the name of a key"
    return next((f"there is no key {k}" for k in args if not is_valid_key(k)), None)


def _validate_event(event: RilEvent) -> str | None:
    name, args = event.name, event.args
    if name in _OPT_POINT_EVENTS:
        return None if not args else _check_numbers(name, args, 2, "X,Y")
    if name in _FIXED_POINT_EVENTS:
        need = _FIXED_POINT_EVENTS[name]
        return _check_numbers(name, args, need, "X,Y" if need == 2 else "X1,Y1,X2,Y2")
    if name == "scroll":
        valid_len = len(args) in (1, 3)
        return (
            _check_numbers(name, args, len(args), "N or N,X,Y")
            if valid_len
            else "scroll takes N or N,X,Y"
        )
    if name in _KEY_REQUIRED_EVENTS or name == "keyup":
        return _check_keys(name, args)
    return None if name in _PASSTHROUGH_EVENTS else f"there is no event {name}"


def validate_step(step: RilStep) -> str | None:
    """Return a human-readable error for an invalid step, or `None` if executable."""
    if isinstance(step, RilBad):
        return f"{step.raw} is not a RIL event"
    if isinstance(step, RilText):
        return None
    bad_held = next((k for k in step.held if k.lower() not in MODIFIERS), None)
    if bad_held is not None:
        return f"{bad_held} is not a key that can be held"
    return _validate_event(step)
