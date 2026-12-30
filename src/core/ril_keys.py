"""RIL key name tables and validators (Layer 0)."""

from __future__ import annotations

MODIFIERS: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "control_l": "ctrl",
    "shift": "shift",
    "shift_l": "shift",
    "alt": "alt",
    "alt_l": "alt",
    "option": "alt",
    "cmd": "cmd",
    "command": "cmd",
    "super": "super",
    "super_l": "super",
    "win": "super",
    "meta": "super",
}

SPECIAL_KEYS = frozenset(
    {
        "return",
        "enter",
        "kp_enter",
        "tab",
        "space",
        "backspace",
        "delete",
        "forwarddelete",
        "escape",
        "esc",
        "left",
        "right",
        "down",
        "up",
        "arrowleft",
        "arrowright",
        "arrowdown",
        "arrowup",
        "print",
        "printscreen",
        "sysrq",
        "home",
        "end",
        "page_up",
        "pageup",
        "page_down",
        "pagedown",
        "insert",
        *(f"f{i}" for i in range(1, 13)),
    }
)

KEY_CHAR_ALIASES: dict[str, str] = {
    "minus": "-",
    "hyphen": "-",
    "plus": "+",
    "equal": "=",
    "equals": "=",
    "underscore": "_",
    "period": ".",
    "dot": ".",
    "comma": ",",
    "slash": "/",
    "backslash": "\\",
    "semicolon": ";",
    "colon": ":",
    "apostrophe": "'",
    "quote": "'",
    "quotedbl": '"',
    "grave": "`",
    "backtick": "`",
    "asciitilde": "~",
    "tilde": "~",
    "bracketleft": "[",
    "bracketright": "]",
    "braceleft": "{",
    "braceright": "}",
    "parenleft": "(",
    "parenright": ")",
    "asterisk": "*",
    "ampersand": "&",
    "percent": "%",
    "dollar": "$",
    "numbersign": "#",
    "at": "@",
    "exclam": "!",
    "question": "?",
    "less": "<",
    "greater": ">",
    "bar": "|",
    "pipe": "|",
    "asciicircum": "^",
}


def resolve_char(key: str) -> str | None:
    """Return the single character represented by `key`, or `None`."""
    resolved = KEY_CHAR_ALIASES.get(key.lower(), key)
    return resolved if len(resolved) == 1 else None


def is_valid_key(key: str) -> bool:
    """Return whether `key` is a recognized modifier, special key, or single character."""
    lowered = key.lower()
    return lowered in MODIFIERS or lowered in SPECIAL_KEYS or resolve_char(key) is not None
