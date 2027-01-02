"""Argument parser and `HarnessConfig` builder for the CLI (Layer 3)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from adapters.stt import all_stt_plugins, available_stt_backends
from adapters.stt_text import VALID_STREAM_SPLITS
from adapters.tts.config import VALID_TTS_BACKENDS, TtsConfig, validate_tts_config
from app.config import AppConfig, describe_config_source, load_app_config
from core.types import HarnessConfig


def _opt_path(value: str) -> Path | None:
    stripped = value.strip()
    return Path(stripped) if stripped else None


def _add_desktop_args(parser: argparse.ArgumentParser, cfg: AppConfig) -> None:
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    parser.add_argument("--language", default=cfg.language, choices=["en", "ru"])
    parser.add_argument("--backend", default=cfg.backend, choices=["auto", "hyprland", "windows"])
    parser.add_argument("--machine", default=cfg.desktop_machine)
    parser.add_argument("--keybinds-file", type=_opt_path, default=cfg.desktop_keybinds_file)
    parser.add_argument("--keybinds", default=cfg.desktop_keybinds)
    parser.add_argument("--monitor", default=cfg.monitor, help="Desktop monitor (default: focus)")


def _add_session_args(parser: argparse.ArgumentParser, cfg: AppConfig) -> None:
    parser.add_argument("--double-esc-ms", type=int, default=cfg.double_esc_ms)
    parser.add_argument(
        "--mouse-override",
        dest="mouse_override",
        action="store_true",
        default=cfg.mouse_override,
    )
    parser.add_argument("--no-mouse-override", dest="mouse_override", action="store_false")
    parser.add_argument(
        "--no-idle-compaction",
        dest="idle_compaction",
        action="store_false",
        default=cfg.idle_compaction,
    )
    parser.add_argument("--idle-debounce-s", type=float, default=cfg.idle_debounce_s)
    parser.add_argument("--task-tail-warmup-s", type=float, default=cfg.task_tail_warmup_s)
    parser.add_argument("--rebake-idle-s", type=float, default=cfg.rebake_idle_s)
    parser.add_argument("--canvas-w", type=int, default=cfg.canvas_w)
    parser.add_argument("--canvas-h", type=int, default=cfg.canvas_h)
    parser.add_argument("--no-thumbs", action="store_true", default=False)
    parser.add_argument(
        "--no-voice-prime",
        dest="voice_prime",
        action="store_false",
        default=cfg.voice_prime,
    )
    parser.add_argument(
        "--cursor-park", default=cfg.cursor_park, choices=["direct", "task", "action"]
    )
    parser.add_argument("--windows-click", default=cfg.windows_click_mode, choices=["mouse", "pen"])
    parser.add_argument("--capture-format", default=cfg.capture_format, choices=["cshm"])
    parser.set_defaults(
        thumb_w=cfg.thumb_w,
        thumb_h=cfg.thumb_h,
        voice_prime_grace_s=cfg.voice_prime_grace_s,
        voice_prime_grace_diff=cfg.voice_prime_grace_diff,
        voice_prime_stale_diff=cfg.voice_prime_stale_diff,
        min_frame_diff_pct=cfg.min_frame_diff_pct,
        preencode=cfg.basalt_preencode,
    )
    parser.add_argument("--timeout", type=float, default=cfg.timeout_s)
    parser.add_argument("--max-turns", type=int, default=cfg.max_turns)
    parser.add_argument("--max-chain-steps", type=int, default=cfg.max_chain_steps)
    parser.add_argument("--single-event", action="store_true", default=False)


def _add_model_args(parser: argparse.ArgumentParser, cfg: AppConfig) -> None:
    parser.add_argument("--basalt-url", default=cfg.basalt_url)
    parser.add_argument("--model", default=cfg.basalt_model)
    parser.add_argument("--effort", default=cfg.effort, choices=["off", "low", "high"])
    parser.add_argument("--temperature", type=float, default=cfg.temperature)
    parser.add_argument("--thinking-temperature", type=float, default=cfg.thinking_temperature)
    parser.add_argument("--frequency-penalty", type=float, default=cfg.frequency_penalty)
    parser.add_argument("--presence-penalty", type=float, default=cfg.presence_penalty)
    parser.add_argument("--repetition-penalty", type=float, default=cfg.repetition_penalty)
    parser.add_argument("--penalty-last-n", type=int, default=cfg.penalty_last_n)
    parser.add_argument("--reasoning-budget", type=int, default=cfg.reasoning_budget)
    parser.add_argument(
        "--dynamic-thinking",
        dest="dynamic_thinking",
        action="store_true",
        default=cfg.dynamic_thinking,
    )
    parser.add_argument("--no-dynamic-thinking", dest="dynamic_thinking", action="store_false")
    parser.add_argument(
        "--thinking-mode",
        default=cfg.thinking_mode,
        choices=["sniper", "first_turn_only", "fast"],
    )
    parser.add_argument(
        "--no-grammar", dest="no_grammar", action="store_true", default=not cfg.use_grammar
    )
    parser.add_argument("--grammar", dest="no_grammar", action="store_false")


def _add_common_args(parser: argparse.ArgumentParser, cfg: AppConfig) -> None:
    _add_desktop_args(parser, cfg)
    _add_model_args(parser, cfg)
    _add_session_args(parser, cfg)
    parser.add_argument("--no-log", dest="no_log", action="store_true", default=not cfg.save_logs)
    parser.add_argument("--log", dest="no_log", action="store_false")
    parser.add_argument(
        "--no-trace", dest="no_trace", action="store_true", default=not cfg.show_trace
    )
    parser.add_argument("--trace", dest="no_trace", action="store_false")
    parser.add_argument("--hud", dest="hud", action="store_true", default=cfg.hud_enabled)
    parser.add_argument("--no-hud", dest="hud", action="store_false")
    parser.add_argument("--hud-port", type=int, default=cfg.hud_port)
    parser.add_argument(
        "--hud-reasoning", dest="hud_reasoning", action="store_true", default=cfg.hud_show_reasoning
    )
    parser.add_argument("--runs-dir", type=Path, default=cfg.runs_dir)
    parser.add_argument("--tts", dest="tts", action="store_true", default=cfg.tts.enabled)
    parser.add_argument("--no-tts", dest="tts", action="store_false")
    parser.add_argument(
        "--tts-backend", choices=sorted(VALID_TTS_BACKENDS), default=cfg.tts.backend
    )
    parser.add_argument("--tts-url", default=cfg.tts.url)
    parser.add_argument("--tts-steps", type=int, default=cfg.tts.num_step)
    parser.add_argument("--tts-voice", default=cfg.tts.voice)
    parser.add_argument("--tts-ref-audio", type=Path, default=cfg.tts.ref_audio)
    parser.add_argument("--tts-ref-text", default=cfg.tts.ref_text)
    parser.set_defaults(tts_base_config=cfg.tts)


def _add_voice_args(parser: argparse.ArgumentParser, cfg: AppConfig) -> None:
    parser.add_argument("--stt-backend", choices=available_stt_backends(), default=cfg.stt_backend)
    parser.add_argument(
        "--stt-stream-split",
        choices=sorted(VALID_STREAM_SPLITS),
        default=cfg.stt_stream_split,
    )
    parser.add_argument("--silence-ms", type=int, default=cfg.silence_ms)
    parser.add_argument("--onset-ms", type=int, default=cfg.onset_ms)
    parser.add_argument("--preroll-ms", type=int, default=cfg.preroll_ms)
    parser.add_argument("--chunk-ms", type=int, default=cfg.chunk_ms)
    parser.add_argument("--vad-threshold", type=float, default=cfg.vad_threshold)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--mic-device", default=cfg.mic_device)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--semantic-model-dir", type=Path, default=cfg.semantic.model_dir)
    parser.add_argument(
        "--no-semantic",
        dest="semantic_enabled",
        action="store_false",
        default=cfg.semantic.enabled,
    )
    for plugin in all_stt_plugins():
        plugin.register_cli_args(parser, cfg.stt_options[plugin.name])
    parser.set_defaults(
        stt_stop_words=cfg.stt_stop_words,
        stt_correction_words=cfg.stt_correction_words,
        stt_base_options=cfg.stt_options,
        semantic_config=cfg.semantic,
    )


def build_parser(cfg: AppConfig | None = None) -> argparse.ArgumentParser:
    """Create the argument parser for `run`, `chat`, `voice`, `look`, and `trace`."""
    resolved = cfg if cfg is not None else AppConfig()
    parser = argparse.ArgumentParser(description="comp-use local computer-use agent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "chat", "voice", "look"):
        cmd = sub.add_parser(name)
        _add_common_args(cmd, resolved)
        if name == "run":
            cmd.add_argument("task")
        elif name == "look":
            cmd.add_argument("--save", type=Path, default=None)
        elif name == "voice":
            _add_voice_args(cmd, resolved)
    tr = sub.add_parser("trace", help="Export trace.jsonl to Perfetto JSON")
    tr.add_argument("trace_jsonl", type=Path)
    tr.add_argument("--out", type=Path, default=None)
    return parser


def _extract_config_path(argv: list[str] | None) -> Path | None:
    items = list(argv) if argv is not None else sys.argv[1:]
    for idx, arg in enumerate(items):
        if arg == "--config" and idx + 1 < len(items):
            return Path(items[idx + 1])
        if arg.startswith("--config="):
            return Path(arg.split("=", 1)[1])
    return None


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Load `config.toml` defaults first, then apply CLI overrides."""
    cfg_path = _extract_config_path(argv)
    cfg = load_app_config(cfg_path)
    args = build_parser(cfg).parse_args(argv)
    args.config_source = describe_config_source(cfg_path)
    return args


def resolve_tts_config(args: argparse.Namespace) -> TtsConfig:
    """Apply CLI `--tts*` overrides on top of the loaded `[tts]` config."""
    base: TtsConfig = args.tts_base_config
    cfg = replace(
        base,
        enabled=bool(args.tts),
        backend=args.tts_backend,
        url=str(args.tts_url).strip().rstrip("/"),
        num_step=int(args.tts_steps),
        voice=str(args.tts_voice).strip(),
        ref_audio=args.tts_ref_audio,
        ref_text=str(args.tts_ref_text).strip(),
    )
    return validate_tts_config(cfg)


def build_harness_config(args: argparse.Namespace) -> HarnessConfig:
    """Build a `HarnessConfig` from parsed CLI arguments."""
    tts_cfg = resolve_tts_config(args)
    return HarnessConfig(
        basalt_url=args.basalt_url,
        basalt_model=args.model,
        canvas_w=args.canvas_w,
        canvas_h=args.canvas_h,
        use_grammar=not args.no_grammar,
        effort=args.effort,
        temperature=args.temperature,
        thinking_temperature=args.thinking_temperature,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        penalty_last_n=args.penalty_last_n,
        reasoning_budget_tokens=args.reasoning_budget,
        dynamic_thinking=args.dynamic_thinking,
        thinking_mode=args.thinking_mode,
        language=args.language,
        double_esc_ms=args.double_esc_ms,
        mouse_override=args.mouse_override,
        idle_compaction=args.idle_compaction,
        idle_debounce_s=args.idle_debounce_s,
        task_tail_warmup_s=args.task_tail_warmup_s,
        rebake_idle_s=args.rebake_idle_s,
        thumb_w=0 if args.no_thumbs else args.thumb_w,
        thumb_h=0 if args.no_thumbs else args.thumb_h,
        voice_prime=args.voice_prime,
        voice_prime_grace_s=args.voice_prime_grace_s,
        voice_prime_grace_diff=args.voice_prime_grace_diff,
        voice_prime_stale_diff=args.voice_prime_stale_diff,
        min_frame_diff_pct=args.min_frame_diff_pct,
        cursor_park=args.cursor_park,
        windows_click_mode=args.windows_click,
        tts_spoken_style=bool(tts_cfg.enabled and tts_cfg.prompt_hint),
        preencode=bool(getattr(args, "preencode", True)),
        capture_format=args.capture_format,
        single_event=bool(args.single_event),
        max_chain_steps=1 if args.single_event else int(args.max_chain_steps),
    )
