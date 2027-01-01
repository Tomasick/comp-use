"""Stdlib-only loader and CLI inspector for `config.toml` (Layer 3)."""

from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adapters.stt import GigaAMOptions, TinyASROptions, available_stt_backends
from app.config_format import format_human_config, format_shell_config
from app.config_stt import (
    default_stt_python,
    default_tinyasr_bin,
    parse_gigaam,
    parse_tinyasr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.toml"
LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
VALID_MODES = frozenset({"voice", "chat", "look"})
VALID_EFFORTS = frozenset({"off", "low", "high"})
VALID_LANGUAGES = frozenset({"en", "ru"})
VALID_BACKENDS = frozenset({"auto", "hyprland", "windows"})
VALID_CURSOR_PARKS = frozenset({"task", "action"})
VALID_WIN_CLICK_MODES = frozenset({"mouse", "pen"})


def _default_gigaam() -> GigaAMOptions:
    return GigaAMOptions(
        python_bin=default_stt_python(REPO_ROOT),
        script_path=REPO_ROOT / "stt" / "worker.py",
        model_dir=REPO_ROOT / "stt" / "models" / "gigaam-v4-320ms",
    )


def _default_tinyasr() -> TinyASROptions:
    return TinyASROptions(
        worker_bin=default_tinyasr_bin(REPO_ROOT),
        model_dir=REPO_ROOT / "stt" / "models" / "tinyasr",
    )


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
    stt_backend: str = "tinyasr"
    silence_ms: int = 480
    vad_threshold: float = 0.5
    mic_device: str | None = None
    stt_stop_words: tuple[str, ...] = ()
    stt_correction_words: tuple[str, ...] = ()
    gigaam: GigaAMOptions = field(default_factory=_default_gigaam)
    tinyasr: TinyASROptions = field(default_factory=_default_tinyasr)

    @property
    def stt_python(self) -> Path:
        return self.gigaam.python_bin

    @property
    def stt_script(self) -> Path:
        return self.gigaam.script_path

    @property
    def stt_model_dir(self) -> Path:
        return self.gigaam.model_dir

    @property
    def future_ms(self) -> int:
        return self.gigaam.future_ms

    @property
    def stt_bin(self) -> Path:
        return self.tinyasr.worker_bin

    @property
    def stt_lang(self) -> str:
        return self.tinyasr.lang


def _resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else base / path


def _opt_str(val: Any) -> str | None:
    text = str(val).strip() if val is not None else ""
    return text or None


def _parse_str_tuple(val: Any, field_name: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, list):
        raise ValueError(f"config option {field_name} must be a list of strings")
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
        ("[stt].backend", cfg.stt_backend, frozenset(available_stt_backends())),
    )
    for field_name, val, allowed in checks:
        if val not in allowed:
            raise ValueError(f"invalid {field_name}={val!r}; expected one of {sorted(allowed)}")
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
    backend = str(stt.get("backend", "tinyasr")).strip().lower()
    return {
        "hud_enabled": bool(hud.get("enabled", False)),
        "hud_auto_launch": bool(hud.get("auto_launch", True)),
        "hud_port": int(hud.get("port", 8765)),
        "hud_show_reasoning": bool(hud.get("show_reasoning", False)),
        "stt_backend": backend,
        "silence_ms": int(stt.get("silence_ms", 480)),
        "vad_threshold": float(stt.get("vad_threshold", 0.5)),
        "mic_device": _opt_str(stt.get("mic_device")),
        "stt_stop_words": _parse_str_tuple(stt.get("stop_words"), "[stt].stop_words"),
        "stt_correction_words": _parse_str_tuple(
            stt.get("correction_words"), "[stt].correction_words"
        ),
        "gigaam": parse_gigaam(stt, base),
        "tinyasr": parse_tinyasr(stt, backend, base),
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


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "LOCAL_CONFIG_PATH",
    "REPO_ROOT",
    "VALID_BACKENDS",
    "VALID_EFFORTS",
    "VALID_LANGUAGES",
    "VALID_MODES",
    "AppConfig",
    "default_stt_python",
    "default_tinyasr_bin",
    "describe_config_source",
    "format_human_config",
    "format_shell_config",
    "load_app_config",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
