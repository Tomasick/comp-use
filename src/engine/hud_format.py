"""Layer 2 HUD presentation helpers: bilingual EN/RU labels, cursor extraction, message prefix."""

from __future__ import annotations

import re

from core.types import RilBad, RilEvent, RilStep, RilText

_MAX_TYPE_PREVIEW = 32
_MESSAGE_OPEN_RE = re.compile(r'«(answer|done|fail)!"')
_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "r": "\r", "t": "\t"}
_KEY_DISPLAY = {
    "super": "Super",
    "meta": "Super",
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "return": "Enter",
    "enter": "Enter",
    "esc": "Esc",
    "escape": "Esc",
    "space": "Space",
    "tab": "Tab",
    "backspace": "Backspace",
}
_STATUS_LABELS: dict[str, dict[str, str]] = {
    "en": {"thinking": "Thinking…", "listening": "Listening…", "stopped": "Stopped"},
    "ru": {"thinking": "Думаю…", "listening": "Слушаю…", "stopped": "Остановлено"},
}
_STATIC_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "triple": "Triple click",
        "right": "Right click",
        "middle": "Middle click",
        "move": "Moving cursor",
        "drag": "Dragging",
        "mousedown": "Mouse down",
        "mouseup": "Mouse up",
        "keyup": "Releasing keys",
        "noop": "Waiting for screen update",
        "answer": "Replying",
        "done": "Replying",
        "fail": "Action failed",
        "bad": "Invalid command",
        "click": "Click",
        "double": "Double click",
        "scroll_down": "Scrolling down",
        "scroll_up": "Scrolling up",
        "key": "Pressing",
        "keydown": "Holding",
        "key_fallback": "key",
        "type": "Typing",
        "action_prefix": "Action",
    },
    "ru": {
        "triple": "Тройной клик",
        "right": "Правый клик",
        "middle": "Средний клик",
        "move": "Навожу курсор",
        "drag": "Перетаскиваю",
        "mousedown": "Зажимаю мышь",
        "mouseup": "Отпускаю мышь",
        "keyup": "Отпускаю клавиши",
        "noop": "Жду обновления экрана",
        "answer": "Отвечаю",
        "done": "Отвечаю",
        "fail": "Не удалось выполнить",
        "bad": "Некорректная команда",
        "click": "Кликаю",
        "double": "Двойной клик",
        "scroll_down": "Прокручиваю вниз",
        "scroll_up": "Прокручиваю вверх",
        "key": "Нажимаю",
        "keydown": "Удерживаю",
        "key_fallback": "клавишу",
        "type": "Печатаю",
        "action_prefix": "Действие",
    },
}
_POINTER_ACTIONS = frozenset(
    {"click", "double", "triple", "right", "middle", "move", "mousedown", "mouseup"}
) | frozenset({"drag", "scroll"})
_BARE_POINTER_ACTIONS = frozenset({"click", "right", "mousedown", "mouseup", "scroll"})


def _norm_lang(lang: str) -> str:
    return "ru" if lang.strip().lower() == "ru" else "en"


def status_label(key: str, *, lang: str = "en") -> str:
    """Return a localized HUD status phrase for `thinking`, `listening`, or `stopped`."""
    return _STATUS_LABELS[_norm_lang(lang)].get(key, key)


def _format_type_preview(text: str, lang: str) -> str:
    compact = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if len(compact) > _MAX_TYPE_PREVIEW:
        compact = compact[: _MAX_TYPE_PREVIEW - 1].rstrip() + "…"
    verb = _STATIC_LABELS[_norm_lang(lang)]["type"]
    return f"{verb} «{compact}»"


def _format_keys(args: tuple[str, ...]) -> str:
    names: list[str] = []
    for token in args:
        lower = token.lower()
        names.append(_KEY_DISPLAY.get(lower, token.upper() if len(token) == 1 else token))
    return "+".join(names)


def _format_xy(args: tuple[str, ...], base: str) -> str:
    if len(args) >= 2:
        try:
            x, y = int(float(args[0])), int(float(args[1]))
            return f"{base} ({x}, {y})"
        except ValueError:
            return base
    return base


def _describe_event(event: RilEvent, lang: str) -> tuple[str, str]:
    labels = _STATIC_LABELS[_norm_lang(lang)]
    name = event.name
    if name in ("click", "double"):
        return (name, _format_xy(event.args, labels[name]))
    if name == "scroll":
        amount = 0
        if event.args:
            try:
                amount = int(float(event.args[0]))
            except ValueError:
                amount = 0
        return (name, labels["scroll_down"] if amount < 0 else labels["scroll_up"])
    if name in ("key", "keydown"):
        combo = _format_keys(event.args)
        target = combo if combo else labels["key_fallback"]
        return (name, f"{labels[name]} {target}")
    if name == "type":
        text = event.args[0] if event.args else ""
        return (name, _format_type_preview(text, lang))
    label = labels.get(name, f"{labels['action_prefix']}: {name}")
    return (name, label)


def _clamp_norm(raw: str) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        return None
    return max(0.0, min(1000.0, val))


def _explicit_cursor(
    step: RilEvent,
) -> tuple[float | None, float | None, float | None, float | None] | None:
    args = step.args
    if step.name == "drag" and len(args) >= 4:
        return (
            _clamp_norm(args[2]),
            _clamp_norm(args[3]),
            _clamp_norm(args[0]),
            _clamp_norm(args[1]),
        )
    if step.name == "scroll" and len(args) >= 3:
        return (_clamp_norm(args[1]), _clamp_norm(args[2]), None, None)
    if step.name != "scroll" and len(args) >= 2:
        return (_clamp_norm(args[0]), _clamp_norm(args[1]), None, None)
    return None


def extract_step_cursor(
    step: RilStep, fallback: tuple[int, int] | None = None
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return `(cursor_x, cursor_y, from_x, from_y)` in normalized `0..1000` coords."""
    if not isinstance(step, RilEvent) or step.name not in _POINTER_ACTIONS:
        return (None, None, None, None)
    explicit = _explicit_cursor(step)
    if explicit is not None:
        return explicit
    if step.name in _BARE_POINTER_ACTIONS and fallback is not None:
        return (float(fallback[0]), float(fallback[1]), None, None)
    return (None, None, None, None)


def extract_scroll_dir(step: RilStep) -> int | None:
    """Return `-1` (down), `1` (up), or `None` for non-scroll/zero-delta steps."""
    if not isinstance(step, RilEvent) or step.name != "scroll" or not step.args:
        return None
    try:
        amount = float(step.args[0])
    except ValueError:
        return None
    if amount < 0:
        return -1
    return 1 if amount > 0 else None


def describe_step(step: RilStep, *, lang: str = "en") -> tuple[str, str]:
    """Translate one RIL step into `(action_kind, localized_label)` for the HUD."""
    if isinstance(step, RilText):
        return ("type", _format_type_preview(step.text, lang))
    if isinstance(step, RilBad):
        return ("bad", _STATIC_LABELS[_norm_lang(lang)]["bad"])
    return _describe_event(step, lang)


def _decode_escape(raw: str, idx: int) -> tuple[str, int] | None:
    if idx + 1 >= len(raw):
        return None
    nxt = raw[idx + 1]
    if nxt in _SIMPLE_ESCAPES:
        return (_SIMPLE_ESCAPES[nxt], idx + 2)
    if nxt != "u":
        return (nxt, idx + 2)
    if idx + 6 > len(raw):
        return None
    hex_digits = raw[idx + 2 : idx + 6]
    try:
        return (chr(int(hex_digits, 16)), idx + 6)
    except ValueError:
        return ("\\u" + hex_digits, idx + 6)


def extract_message_prefix(raw_text: str) -> tuple[str | None, str]:
    """Incrementally decode message text inside `«(answer|done|fail)!"..."»`."""
    match = _MESSAGE_OPEN_RE.search(raw_text)
    if match is None:
        return (None, "")
    kind = match.group(1)
    idx = match.end()
    length = len(raw_text)
    out: list[str] = []
    while idx < length:
        ch = raw_text[idx]
        if ch == '"':
            break
        if ch != "\\":
            out.append(ch)
            idx += 1
            continue
        decoded = _decode_escape(raw_text, idx)
        if decoded is None:
            break
        piece, idx = decoded
        out.append(piece)
    return (kind, "".join(out))
