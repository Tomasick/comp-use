"""Validation rules and allowed enum constants for `AppConfig` (Layer 3)."""

from __future__ import annotations

from typing import Any

from adapters.stt import available_stt_backends
from adapters.stt_text import VALID_STREAM_SPLITS

VALID_MODES = frozenset({"voice", "chat", "look"})
VALID_EFFORTS = frozenset({"off", "low", "high"})
VALID_LANGUAGES = frozenset({"en", "ru"})
VALID_BACKENDS = frozenset({"auto", "hyprland", "windows"})
VALID_CURSOR_PARKS = frozenset({"direct", "task", "action"})
VALID_WIN_CLICK_MODES = frozenset({"mouse", "pen"})
VALID_THINKING_MODES = frozenset({"sniper", "first_turn_only", "fast"})
VALID_CAPTURE_FORMATS = frozenset({"cshm"})
MAX_ALLOWED_CHAIN_STEPS = 6


def validate_app_config(cfg: Any) -> Any:
    """Validate enum values and numeric bounds on a parsed `AppConfig`."""
    checks = (
        ("[app].mode", cfg.mode, VALID_MODES),
        ("[app].language", cfg.language, VALID_LANGUAGES),
        ("[model].effort", cfg.effort, VALID_EFFORTS),
        ("[model].thinking_mode", cfg.thinking_mode, VALID_THINKING_MODES),
        ("[session].capture_format", cfg.capture_format, VALID_CAPTURE_FORMATS),
        ("[platform].backend", cfg.backend, VALID_BACKENDS),
        ("[session].cursor_park", cfg.cursor_park, VALID_CURSOR_PARKS),
        ("[session].windows_click_mode", cfg.windows_click_mode, VALID_WIN_CLICK_MODES),
        ("[stt].backend", cfg.stt_backend, frozenset(available_stt_backends())),
        ("[stt].stream_split", cfg.stt_stream_split, VALID_STREAM_SPLITS),
    )
    for field_name, val, allowed in checks:
        if val not in allowed:
            raise ValueError(f"invalid {field_name}={val!r}; expected one of {sorted(allowed)}")
    if cfg.canvas_w <= 0 or cfg.canvas_h <= 0 or cfg.canvas_w % 16 or cfg.canvas_h % 16:
        raise ValueError(
            f"invalid [session].canvas={cfg.canvas_w}x{cfg.canvas_h}; need positive multiples of 16"
        )
    if not (0.0 <= cfg.min_frame_diff_pct <= 1.0):
        raise ValueError(
            f"invalid [session].min_frame_diff_pct={cfg.min_frame_diff_pct!r}; "
            "expected a value in 0.0..1.0"
        )
    if not (1 <= cfg.max_chain_steps <= MAX_ALLOWED_CHAIN_STEPS):
        raise ValueError(
            f"invalid [session].max_chain_steps={cfg.max_chain_steps!r}; "
            f"expected an integer in 1..{MAX_ALLOWED_CHAIN_STEPS}"
        )
    return cfg
