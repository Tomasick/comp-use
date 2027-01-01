"""Cross-platform launcher for `comp-use` (mirrors `start.sh` on Windows and Linux)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from app.config import (  # noqa: E402  # adds src/ to sys.path
    AppConfig,
    describe_config_source,
    format_human_config,
    load_app_config,
)


def _hud_binary() -> Path:
    exe = "comp-use-hud.exe" if sys.platform == "win32" else "comp-use-hud"
    ws = ROOT / "native" / "target" / "release" / exe
    return ws if ws.is_file() else ROOT / "native" / "hud-overlay" / "target" / "release" / exe


def _basalt_ready(url: str) -> bool:
    if not url.startswith(("http://", "https://")):
        return False
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=2.0) as resp:  # noqa: S310  # validated http/https scheme
            data = json.loads(resp.read().decode("utf-8", "replace"))
            return bool(data.get("loaded"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def _start_basalt(cfg: AppConfig) -> subprocess.Popen[bytes] | None:
    if not cfg.basalt_auto_start:
        print(
            f"[start] Basalt is not running at {cfg.basalt_url} ([basalt].auto_start = false).",
            file=sys.stderr,
        )
        return None
    env = os.environ.copy()
    if cfg.basalt_extra_path:
        env["PATH"] = os.pathsep.join([*cfg.basalt_extra_path, env.get("PATH", "")])
    if sys.platform == "win32":
        exe = cfg.basalt_dir / "bin" / "basalt.exe"
        if not exe.is_file():
            print(f"[start] Basalt executable not found: {exe}", file=sys.stderr)
            return None
        cmd = [str(exe), "serve", "--config", str(cfg.basalt_config)]
    else:
        script = cfg.basalt_dir / "run_basalt.sh"
        if not script.is_file():
            print(f"[start] Basalt runner not found: {script}", file=sys.stderr)
            return None
        cmd = [str(script), "serve", "--config", str(cfg.basalt_config)]
    log_path = ROOT / "basalt.log"
    (cfg.basalt_dir.parent / ".cache").mkdir(parents=True, exist_ok=True)
    print(f"[start] Starting Basalt (log: {log_path})...", flush=True)
    log_file = log_path.open("wb")
    proc = subprocess.Popen(
        cmd, cwd=cfg.basalt_dir, stdout=log_file, stderr=subprocess.STDOUT, env=env
    )
    for _ in range(60):
        if _basalt_ready(cfg.basalt_url):
            print("[start] Basalt ready.", flush=True)
            return proc
        if proc.poll() is not None:
            print(f"[start] Basalt exited early. Check {log_path}", file=sys.stderr)
            return None
        time.sleep(2.0)
    print(f"[start] Timed out waiting for Basalt. Check {log_path}", file=sys.stderr)
    return None


_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--backend",
        "--language",
        "--machine",
        "--keybinds",
        "--monitor",
        "--basalt-url",
        "--model",
        "--effort",
        "--temperature",
        "--thinking-temperature",
        "--frequency-penalty",
        "--presence-penalty",
        "--repetition-penalty",
        "--penalty-last-n",
        "--reasoning-budget",
        "--double-esc-ms",
        "--idle-debounce-s",
        "--task-tail-warmup-s",
        "--rebake-idle-s",
        "--cursor-park",
        "--windows-click",
        "--timeout",
        "--max-turns",
        "--hud-port",
        "--runs-dir",
        "--stt-backend",
        "--stt-stream-split",
        "--stt-bin",
        "--stt-tinyasr-model-dir",
        "--stt-lang",
        "--stt-langs",
        "--stt-threads",
        "--stt-beam",
        "--stt-python",
        "--stt-script",
        "--stt-model-dir",
        "--silence-ms",
        "--onset-ms",
        "--preroll-ms",
        "--chunk-ms",
        "--vad-threshold",
        "--future-ms",
        "--semantic-model-dir",
        "--audio",
        "--mic-device",
        "--save",
    }
)


def _parse_launcher_args(
    argv: list[str],
) -> tuple[Path | None, bool, str | None, str | None, list[str]]:
    cfg_path: Path | None = None
    show_config = False
    mode: str | None = None
    task: str | None = None
    extra: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        i += 1
        if arg == "--config" and i < len(argv):
            cfg_path = Path(argv[i])
            i += 1
            continue
        if arg.startswith("--config="):
            cfg_path = Path(arg.split("=", 1)[1])
            continue
        if arg == "--show-config":
            show_config = True
            continue
        if arg in ("--voice", "--chat", "--look"):
            mode = arg[2:]
            continue
        if arg in _VALUE_FLAGS and i < len(argv):
            extra.extend([arg, argv[i]])
            i += 1
            continue
        if not arg.startswith("-") and task is None:
            task, mode = arg, "run"
            continue
        extra.append(arg)
    return cfg_path, show_config, mode, task, extra


def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()


def main(argv: list[str] | None = None) -> int:
    """Launch `comp-use` using `config.toml` defaults."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cfg_path, show_config, mode_override, task, extra = _parse_launcher_args(raw_args)
    cfg = load_app_config(cfg_path)
    if show_config:
        print(format_human_config(cfg, describe_config_source(cfg_path)))
        return 0
    mode = mode_override or cfg.mode
    dry_run = "--dry-run" in extra
    basalt_proc: subprocess.Popen[bytes] | None = None
    hud_proc: subprocess.Popen[bytes] | None = None
    try:
        if not dry_run and mode != "look" and not _basalt_ready(cfg.basalt_url):
            basalt_proc = _start_basalt(cfg)
            if basalt_proc is None:
                return 1
        hud_enabled = (cfg.hud_enabled and "--no-hud" not in extra) or ("--hud" in extra)
        hud_bin = _hud_binary()
        if not dry_run and hud_enabled and cfg.hud_auto_launch and hud_bin.is_file():
            ws_url = f"ws://127.0.0.1:{cfg.hud_port}/ws"
            hud_proc = subprocess.Popen(
                [str(hud_bin), "--ws", ws_url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        app_cmd = [sys.executable, "-m", "app", mode]
        if mode == "run" and task is not None:
            app_cmd.append(task)
        if cfg_path is not None:
            app_cmd.extend(["--config", str(cfg_path)])
        app_cmd.extend(extra)
        env = {**os.environ, "PYTHONPATH": SRC_DIR, "PYTHONUTF8": "1"}
        return subprocess.call(app_cmd, env=env)
    finally:
        _stop_proc(hud_proc)
        _stop_proc(basalt_proc)


if __name__ == "__main__":
    raise SystemExit(main())
