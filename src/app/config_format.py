"""Human- and shell-readable formatters for `AppConfig` (Layer 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adapters.semantic.config import format_semantic_config
from adapters.stt import get_stt_plugin
from adapters.tts.config import format_tts_config


def format_shell_config(cfg: Any) -> str:
    """Format shell-safe `KEY=VALUE` lines for `start.sh` without using `eval`."""
    rows = (
        ("mode", cfg.mode),
        ("backend", cfg.backend),
        ("monitor", cfg.monitor or ""),
        ("basalt_dir", str(cfg.basalt_dir)),
        ("basalt_config", str(cfg.basalt_config)),
        ("basalt_url", cfg.basalt_url),
        ("basalt_auto_start", "1" if cfg.basalt_auto_start else "0"),
        ("hud_enabled", "1" if cfg.hud_enabled else "0"),
        ("hud_auto_launch", "1" if cfg.hud_auto_launch else "0"),
        ("hud_port", str(cfg.hud_port)),
    )
    return "\n".join(f"{k}={v}" for k, v in rows)


def format_human_config(cfg: Any, source: Path | str | None) -> str:
    """Format a readable summary of the effective configuration."""
    src_label = str(source) if source is not None else "(built-in defaults)"
    plugin = get_stt_plugin(cfg.stt_backend)
    backend_line = plugin.format_config(cfg.stt_options[plugin.name])
    lines = [
        f"comp-use config ({src_label}):",
        f"  [app]     mode={cfg.mode} language={cfg.language} backend={cfg.backend} "
        f"monitor={cfg.monitor or '<focused>'} "
        f"runs_dir={cfg.runs_dir} save_logs={cfg.save_logs} show_trace={cfg.show_trace}",
        f"  [desktop] machine={cfg.desktop_machine or '<default>'} "
        f"keybinds_file={cfg.desktop_keybinds_file or '<none>'} "
        f"keybinds={cfg.desktop_keybinds or '<none>'}",
        f"  [basalt]  dir={cfg.basalt_dir} config={cfg.basalt_config} "
        f"url={cfg.basalt_url} model={cfg.basalt_model} auto_start={cfg.basalt_auto_start}",
        f"  [model]   effort={cfg.effort} budget={cfg.reasoning_budget} "
        f"dyn_think={cfg.dynamic_thinking} think_mode={cfg.thinking_mode} "
        f"grammar={cfg.use_grammar} temp={cfg.temperature} think_temp={cfg.thinking_temperature} "
        f"freq_p={cfg.frequency_penalty} pres_p={cfg.presence_penalty} "
        f"rep_p={cfg.repetition_penalty} last_n={cfg.penalty_last_n}",
        f"  [session] timeout_s={cfg.timeout_s} max_turns={cfg.max_turns} "
        f"max_chain_steps={cfg.max_chain_steps} "
        f"double_esc_ms={cfg.double_esc_ms} mouse_override={cfg.mouse_override} "
        f"idle_compaction={cfg.idle_compaction} "
        f"idle_debounce_s={cfg.idle_debounce_s} "
        f"task_tail_warmup_s={cfg.task_tail_warmup_s} "
        f"rebake_idle_s={cfg.rebake_idle_s} "
        f"canvas={cfg.canvas_w}x{cfg.canvas_h} "
        f"thumb={cfg.thumb_w}x{cfg.thumb_h} "
        f"voice_prime={cfg.voice_prime} "
        f"prime_grace_s={cfg.voice_prime_grace_s} "
        f"prime_grace_diff={cfg.voice_prime_grace_diff} "
        f"prime_stale_diff={cfg.voice_prime_stale_diff} "
        f"min_frame_diff_pct={cfg.min_frame_diff_pct} "
        f"cursor_park={cfg.cursor_park} "
        f"windows_click_mode={cfg.windows_click_mode} capture_format={cfg.capture_format}",
        f"  [hud]     enabled={cfg.hud_enabled} auto_launch={cfg.hud_auto_launch} "
        f"port={cfg.hud_port} show_reasoning={cfg.hud_show_reasoning}",
        f"  [stt]     backend={cfg.stt_backend} stream_split={cfg.stt_stream_split} "
        f"silence_ms={cfg.silence_ms} onset_ms={cfg.onset_ms} "
        f"preroll_ms={cfg.preroll_ms} chunk_ms={cfg.chunk_ms} "
        f"vad={cfg.vad_threshold} mic={cfg.mic_device or '<default>'} "
        f"stop_words={list(cfg.stt_stop_words) or '<default>'} "
        f"correction_words={list(cfg.stt_correction_words) or '<default>'}",
        backend_line,
        format_semantic_config(cfg.semantic),
        format_tts_config(cfg.tts),
    ]
    return "\n".join(lines)
