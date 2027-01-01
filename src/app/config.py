"""Stdlib-only loader and CLI inspector for `config.toml` (Layer 3)."""

from __future__ import annotations

import argparse
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.toml"
LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
VALID_MODES = frozenset({"voice", "chat", "look"})
VALID_EFFORTS = frozenset({"off", "low", "high"})
VALID_LANGUAGES = frozenset({"en", "ru"})
VALID_BACKENDS = frozenset({"auto", "hyprland", "windows"})
VALID_CURSOR_PARKS = frozenset({"task", "action"})
VALID_WIN_CLICK_MODES = frozenset({"mouse", "pen"})
VALID_STT_BACKENDS = frozenset({"gigaam", "tinyasr"})


def default_tinyasr_bin(base: Path, *, platform: str | None = None) -> Path:
    """Return the default native TinyASR worker binary path for the target OS."""
    plat = platform if platform is not None else sys.platform
    exe = "tinyasr-worker.exe" if plat == "win32" else "tinyasr-worker"
    return base / "native" / "target" / "release" / exe


def default_stt_python(base: Path, *, platform: str | None = None) -> Path:
    """Return the default CPU STT venv Python path for the target OS."""
    plat = platform if platform is not None else sys.platform
    rel = "stt/.venv/Scripts/python.exe" if plat == "win32" else "stt/.venv/bin/python"
    return base / rel


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Resolved application configuration loaded from `config.toml`."""

    mode: str = "voice"
    language: str = "en"
    backend: str = "auto"
    monitor: str | None = None
    runs_dir: Path = REPO_ROOT / "runs"
    save_logs: bool = True
    show_trace: bool = True
    desktop_machine: str = ""
    desktop_keybinds: str = ""
    basalt_dir: Path = REPO_ROOT / "basalt"
    basalt_config: Path = REPO_ROOT / "basalt" / "basalt_config.json"
    basalt_url: str = "http://127.0.0.1:8080"
    basalt_model: str = "qwen4"
    basalt_auto_start: bool = True
    basalt_extra_path: tuple[str, ...] = ()
    effort: str = "low"
    reasoning_budget: int = 512
    use_grammar: bool = True
    temperature: float = 0.3
    thinking_temperature: float = 0.6
    frequency_penalty: float = 0.25
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    penalty_last_n: int = 64
    timeout_s: float = 300.0
    max_turns: int = 100
    double_esc_ms: int = 450
    mouse_override: bool = False
    idle_compaction: bool = True
    idle_debounce_s: float = 4.0
    task_tail_warmup_s: float = 12.0
    rebake_idle_s: float = 60.0
    thumb_w: int = 512
    thumb_h: int = 288
    voice_prime: bool = True
    cursor_park: str = "action"
    windows_click_mode: str = "mouse"
    hud_enabled: bool = False
    hud_auto_launch: bool = True
    hud_port: int = 8765
    hud_show_reasoning: bool = False
    stt_python: Path = REPO_ROOT / "stt" / ".venv" / "bin" / "python"
    stt_script: Path = REPO_ROOT / "stt" / "worker.py"
    stt_model_dir: Path = REPO_ROOT / "stt" / "models" / "gigaam-v4-320ms"
    stt_backend: str = "gigaam"
    stt_bin: Path = REPO_ROOT / "native" / "target" / "release" / "tinyasr-worker"
    stt_lang: str = "ru"
    silence_ms: int = 480
    vad_threshold: float = 0.5
    future_ms: int = 320
    mic_device: str | None = None
    stt_stop_words: tuple[str, ...] = ()
    stt_correction_words: tuple[str, ...] = ()


def _resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else base / path


def _opt_str(val: Any) -> str | None:
    text = str(val).strip() if val is not None else ""
    return text or None


def _parse_str_tuple(val: Any, field: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, list):
        raise ValueError(f"config option {field} must be a list of strings")
    return tuple(s for item in val if (s := str(item).strip()))


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    val = data.get(name, {})
    if not isinstance(val, dict):
        raise ValueError(f"config section [{name}] must be a table")
    return val


def _validate(cfg: AppConfig) -> AppConfig:
    checks = (
        ("[app].mode", cfg.mode, VALID_MODES),
        ("[app].language", cfg.language, VALID_LANGUAGES),
        ("[model].effort", cfg.effort, VALID_EFFORTS),
        ("[platform].backend", cfg.backend, VALID_BACKENDS),
        ("[session].cursor_park", cfg.cursor_park, VALID_CURSOR_PARKS),
        ("[session].windows_click_mode", cfg.windows_click_mode, VALID_WIN_CLICK_MODES),
        ("[stt].backend", cfg.stt_backend, VALID_STT_BACKENDS),
    )
    for field, val, allowed in checks:
        if val not in allowed:
            raise ValueError(f"invalid {field}={val!r}; expected one of {sorted(allowed)}")
    return cfg


def _parse_app_and_basalt(data: dict[str, Any], base: Path) -> dict[str, Any]:
    app, desk, bas = _section(data, "app"), _section(data, "desktop"), _section(data, "basalt")
    plat = _section(data, "platform")
    return {
        "mode": str(app.get("mode", "voice")).strip().lower(),
        "language": str(app.get("language", "en")).strip().lower(),
        "backend": str(plat.get("backend", "auto")).strip().lower(),
        "monitor": _opt_str(app.get("monitor")),
        "runs_dir": _resolve_path(str(app.get("runs_dir", "runs")), base),
        "save_logs": bool(app.get("save_logs", True)),
        "show_trace": bool(app.get("show_trace", True)),
        "desktop_machine": str(desk.get("machine", "")).strip(),
        "desktop_keybinds": str(desk.get("keybinds", "")).strip(),
        "basalt_dir": _resolve_path(str(bas.get("dir", "basalt")), base),
        "basalt_config": _resolve_path(str(bas.get("config", "basalt/basalt_config.json")), base),
        "basalt_url": str(bas.get("url", "http://127.0.0.1:8080")).strip(),
        "basalt_model": str(bas.get("model", "qwen4")).strip(),
        "basalt_auto_start": bool(bas.get("auto_start", True)),
        "basalt_extra_path": _parse_str_tuple(bas.get("extra_path"), "[basalt].extra_path"),
    }


def _parse_model_and_session(data: dict[str, Any]) -> dict[str, Any]:
    mdl, ses = _section(data, "model"), _section(data, "session")
    return {
        "effort": str(mdl.get("effort", "low")).strip().lower(),
        "reasoning_budget": int(mdl.get("reasoning_budget", 512)),
        "use_grammar": bool(mdl.get("use_grammar", True)),
        "temperature": float(mdl.get("temperature", 0.3)),
        "thinking_temperature": float(mdl.get("thinking_temperature", 0.6)),
        "frequency_penalty": float(mdl.get("frequency_penalty", 0.25)),
        "presence_penalty": float(mdl.get("presence_penalty", 0.0)),
        "repetition_penalty": float(mdl.get("repetition_penalty", 1.0)),
        "penalty_last_n": int(mdl.get("penalty_last_n", 64)),
        "timeout_s": float(ses.get("timeout_s", 300.0)),
        "max_turns": int(ses.get("max_turns", 100)),
        "double_esc_ms": int(ses.get("double_esc_ms", 450)),
        "mouse_override": bool(ses.get("mouse_override", False)),
        "idle_compaction": bool(ses.get("idle_compaction", True)),
        "idle_debounce_s": float(ses.get("idle_debounce_s", 4.0)),
        "task_tail_warmup_s": float(ses.get("task_tail_warmup_s", 12.0)),
        "rebake_idle_s": float(ses.get("rebake_idle_s", 60.0)),
        "thumb_w": int(ses.get("thumb_w", 512)),
        "thumb_h": int(ses.get("thumb_h", 288)),
        "voice_prime": bool(ses.get("voice_prime", True)),
        "cursor_park": str(ses.get("cursor_park", "action")).strip().lower(),
        "windows_click_mode": str(ses.get("windows_click_mode", "mouse")).strip().lower(),
    }


def _parse_hud_and_stt(data: dict[str, Any], base: Path) -> dict[str, Any]:
    hud, stt = _section(data, "hud"), _section(data, "stt")
    raw_stt_py = str(stt.get("python", "auto")).strip()
    stt_py = (
        default_stt_python(base)
        if not raw_stt_py or raw_stt_py.lower() == "auto"
        else _resolve_path(raw_stt_py, base)
    )
    raw_stt_bin = str(stt.get("bin", "auto")).strip()
    stt_bin = (
        default_tinyasr_bin(base)
        if not raw_stt_bin or raw_stt_bin.lower() == "auto"
        else _resolve_path(raw_stt_bin, base)
    )
    return {
        "hud_enabled": bool(hud.get("enabled", False)),
        "hud_auto_launch": bool(hud.get("auto_launch", True)),
        "hud_port": int(hud.get("port", 8765)),
        "hud_show_reasoning": bool(hud.get("show_reasoning", False)),
        "stt_python": stt_py,
        "stt_script": _resolve_path(str(stt.get("script", "stt/worker.py")), base),
        "stt_model_dir": _resolve_path(
            str(stt.get("model_dir", "stt/models/gigaam-v4-320ms")), base
        ),
        "stt_backend": str(stt.get("backend", "gigaam")).strip().lower(),
        "stt_bin": stt_bin,
        "stt_lang": str(stt.get("lang", "ru")).strip().lower() or "ru",
        "silence_ms": int(stt.get("silence_ms", 480)),
        "vad_threshold": float(stt.get("vad_threshold", 0.5)),
        "future_ms": int(stt.get("future_ms", 320)),
        "mic_device": _opt_str(stt.get("mic_device")),
        "stt_stop_words": _parse_str_tuple(stt.get("stop_words"), "[stt].stop_words"),
        "stt_correction_words": _parse_str_tuple(
            stt.get("correction_words"), "[stt].correction_words"
        ),
    }


def _build_from_dict(data: dict[str, Any], base: Path) -> AppConfig:
    return _validate(
        AppConfig(
            **_parse_app_and_basalt(data, base),
            **_parse_model_and_session(data),
            **_parse_hud_and_stt(data, base),
        )
    )


def _merge_toml_tables(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_toml_tables(merged[key], val)
        else:
            merged[key] = val
    return merged


def describe_config_source(path: Path | None = None, *, local_path: Path | None = None) -> str:
    """Return a readable description of the resolved config file(s)."""
    if path is not None:
        return str(path.resolve())
    local = local_path if local_path is not None else LOCAL_CONFIG_PATH
    files = [str(p) for p in (DEFAULT_CONFIG_PATH, local) if p.is_file()]
    return " + ".join(files) if files else "(built-in defaults)"


def load_app_config(path: Path | None = None, *, local_path: Path | None = None) -> AppConfig:
    """Load `AppConfig` from `config.toml` merged with optional `config.local.toml`."""
    if path is not None:
        target = path.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"config file not found: {target}")
        return _build_from_dict(tomllib.loads(target.read_text(encoding="utf-8")), target.parent)
    local = local_path if local_path is not None else LOCAL_CONFIG_PATH
    data: dict[str, Any] = {}
    for candidate in (DEFAULT_CONFIG_PATH, local):
        if candidate.is_file():
            data = _merge_toml_tables(data, tomllib.loads(candidate.read_text(encoding="utf-8")))
    return _build_from_dict(data, DEFAULT_CONFIG_PATH.parent) if data else AppConfig()


def format_shell_config(cfg: AppConfig) -> str:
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


def format_human_config(cfg: AppConfig, source: Path | str | None) -> str:
    """Format a readable summary of the effective configuration."""
    src_label = str(source) if source is not None else "(built-in defaults)"
    lines = [
        f"comp-use config ({src_label}):",
        f"  [app]     mode={cfg.mode} language={cfg.language} backend={cfg.backend} "
        f"monitor={cfg.monitor or '<focused>'} "
        f"runs_dir={cfg.runs_dir} save_logs={cfg.save_logs} show_trace={cfg.show_trace}",
        f"  [desktop] machine={cfg.desktop_machine or '<default>'} "
        f"keybinds={cfg.desktop_keybinds or '<none>'}",
        f"  [basalt]  dir={cfg.basalt_dir} config={cfg.basalt_config} "
        f"url={cfg.basalt_url} model={cfg.basalt_model} auto_start={cfg.basalt_auto_start}",
        f"  [model]   effort={cfg.effort} budget={cfg.reasoning_budget} "
        f"grammar={cfg.use_grammar} temp={cfg.temperature} think_temp={cfg.thinking_temperature} "
        f"freq_p={cfg.frequency_penalty} pres_p={cfg.presence_penalty} "
        f"rep_p={cfg.repetition_penalty} last_n={cfg.penalty_last_n}",
        f"  [session] timeout_s={cfg.timeout_s} max_turns={cfg.max_turns} "
        f"double_esc_ms={cfg.double_esc_ms} mouse_override={cfg.mouse_override} "
        f"idle_compaction={cfg.idle_compaction} "
        f"idle_debounce_s={cfg.idle_debounce_s} "
        f"task_tail_warmup_s={cfg.task_tail_warmup_s} "
        f"rebake_idle_s={cfg.rebake_idle_s} "
        f"thumb={cfg.thumb_w}x{cfg.thumb_h} "
        f"voice_prime={cfg.voice_prime} "
        f"cursor_park={cfg.cursor_park} "
        f"windows_click_mode={cfg.windows_click_mode}",
        f"  [hud]     enabled={cfg.hud_enabled} auto_launch={cfg.hud_auto_launch} "
        f"port={cfg.hud_port} show_reasoning={cfg.hud_show_reasoning}",
        f"  [stt]     python={cfg.stt_python} script={cfg.stt_script} "
        f"model_dir={cfg.stt_model_dir} silence_ms={cfg.silence_ms} "
        f"vad={cfg.vad_threshold} future_ms={cfg.future_ms} mic={cfg.mic_device or '<default>'} "
        f"stop_words={list(cfg.stt_stop_words) or '<default>'} "
        f"correction_words={list(cfg.stt_correction_words) or '<default>'}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI inspector invoked by `start.sh`."""
    parser = argparse.ArgumentParser(description="Inspect comp-use config.toml")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--shell", action="store_true", help="Print KEY=VALUE lines for bash")
    args = parser.parse_args(argv)
    source = describe_config_source(args.config)
    cfg = load_app_config(args.config)
    print(format_shell_config(cfg) if args.shell else format_human_config(cfg, source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
