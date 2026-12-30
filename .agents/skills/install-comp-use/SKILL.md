---
name: install-comp-use
description: >-
  Install, configure, and verify comp-use on Linux (Hyprland/Wayland) or
  Windows 10/11. Use when setting up the repository, wiring external Basalt
  and Qwen4 weights, installing optional CPU-only GigaAM-v4 STT, or diagnosing
  install/startup failures.
---

# Installing `comp-use`

Runbook for bringing `comp-use` from a fresh clone to a verified local setup on **Linux (Hyprland / Wayland)** or **Windows 10/11**.

## What Is Bundled vs External

- **Bundled:** Python harness (`src/`), Rust desktop bridges (`native/wayland-bridge`, `native/windows-bridge`, shared `native/bridge-core`), optional Rust HUD (`native/hud-overlay`), CPU STT worker (`stt/worker.py`), and template configs (`config.toml`, `basalt/basalt_config.json`).
- **External (user-provided):** **Basalt** inference engine + **Qwen4** `.basalt` weights (must be running or reachable via `config.toml`).
- **Optional (voice mode only):** **GigaAM-v4** ONNX weights in `stt/models/gigaam-v4-320ms/`.

---

## Step 1 — Check OS & Prerequisites

Detect the target OS and confirm required tools exist on `PATH` before running any installer:

- **Both OS:** Python `3.12+`, Rust toolchain (`rustup` / `cargo`), and `uv` (required on Windows by `install.ps1`; recommended on Linux).
- **Linux (Hyprland / Wayland):**
  - Wayland compositor with `zwlr_screencopy_manager_v1`, `zwlr_virtual_pointer_v1`, `zwp_virtual_keyboard_v1`, and `zwlr_layer_shell_v1`.
  - User in `input` group for the Double-Esc fail-safe (`/dev/input/event*`).
  - `parec` (`pipewire-pulse`) for voice mode, `curl` for Basalt health checks; optional `wl-clipboard` (fast clipboard paste) and `ffmpeg` (`--audio` testing).
- **Windows 10/11:**
  - PowerShell and `uv`.
  - MSVC Build Tools (Visual Studio C++ workload) so Cargo can compile `windows-bridge.exe` and `comp-use-hud.exe`.

**Completion criterion:** Every required tool for the target OS is confirmed on `PATH`, or missing prerequisites are installed / reported to the user before continuing.

---

## Step 2 — Run Platform Installer

Run the OS-matching installer from the repository root:

- **Linux:**
  ```bash
  ./install.sh               # .venv (aiohttp) + Rust binaries + CPU-only STT (stt/.venv)
  # Optional flags: --skip-stt | --skip-hud | --skip-rust
  ```
- **Windows (PowerShell):**
  ```powershell
  .\install.ps1              # .venv (aiohttp, sounddevice) + windows-bridge.exe + comp-use-hud.exe + CPU-only STT
  # Optional flags: -SkipStt | -SkipHud | -SkipRust
  ```

> **VRAM guardrail:** `stt/.venv` MUST install **CPU-only** PyTorch (`--index-url https://download.pytorch.org/whl/cpu`; pinned `torch>=2.6,<2.10` `torchaudio>=2.6,<2.10` on Windows). Never let `pip`/`uv` replace it with a CUDA wheel — all 12 GB VRAM must stay free for Basalt.

**Completion criterion:**
- `.venv` exists with core dependencies installed.
- Release binaries built with `RUSTFLAGS="-D warnings"` and exit code `0` (`wayland-bridge` or `windows-bridge.exe`, plus `comp-use-hud` unless skipped).
- `stt/.venv` exists unless STT was explicitly skipped.

---

## Step 3 — Configure External Basalt & Qwen4

1. Check whether Basalt is already serving at `http://127.0.0.1:8080/health` and returns `"loaded": true`.
2. If not running, **ask the user** for the real path to their Basalt directory and Qwen4 `.basalt` weights (never invent paths), then update:
   - **`config.toml`:**
     - `[basalt].dir` — directory containing `run_basalt.sh` (Linux) or `bin/basalt.exe` (Windows).
     - `[basalt].config` — path to `basalt_config.json` (defaults to `"basalt/basalt_config.json"`).
     - If Basalt runs on another host/port or is managed manually, set `[basalt].url` and `auto_start = false`.
     - **Windows CUDA DLLs:** if `basalt.exe` fails to load CUDA 13 DLLs during auto-start, add those DLL directories to `[basalt].extra_path = [...]`.
   - **`basalt/basalt_config.json`:**
     - Update `"model"` to the actual `.basalt` weights path.
     - Preserve these required keys: `"vision": "dynamic"`, `"media-cache": true`, `"grammar": true`, `"gbnf-grammar": "on"`.
     - Optional: add `"expert-profile-save"` (ensure its parent directory exists) to persist MoE expert-cache profile across restarts.

**Completion criterion:** `config.toml` and `basalt/basalt_config.json` reference verified existing paths (or a live `[basalt].url` returning `"loaded": true`).

---

## Step 4 — Optional Voice Mode (CPU GigaAM-v4 STT)

Skip this step if the user only needs `--chat` / single-task mode.

- Confirm `gigaam-v4-320ms` ONNX weights exist in `stt/models/gigaam-v4-320ms/` (or update `[stt].model_dir` in `config.toml`).
- Keep `[stt].python = "auto"` so the launcher selects the OS-appropriate `stt/.venv` Python automatically.

**Completion criterion:** Configured `[stt].model_dir` exists on disk, or voice mode is explicitly deferred.

---

## Step 5 — Staged Verification

Run in order; stop and resolve the first failure before proceeding:

1. **Config resolution:**
   - Linux: `./start.sh --show-config`
   - Windows: `.\start.ps1 --show-config`
   - Expect: exit `0` and the right OS backend (`hyprland` or `windows`).
2. **Desktop bridge (no GPU needed):**
   - Linux: `./start.sh --look`
   - Windows: `.\start.ps1 --look`
   - Expect: prints monitor geometry and captures a frame.
3. **Voice dry-run (optional, no GPU needed):**
   - Linux: `./start.sh --voice --dry-run`
   - Windows: `.\start.ps1 --voice --dry-run`
   - Expect: STT worker reports ready (`CUDA_VISIBLE_DEVICES=""`).
4. **End-to-end Basalt check:**
   - Linux: `./start.sh --chat`
   - Windows: `.\start.ps1 --chat`
   - Or confirm `http://127.0.0.1:8080/health` returns `"loaded": true`.
5. **Repo quality gate (optional, for dev setups):**
   - Linux: `./check.py` | Windows: `python check.py`
   - Expect: exit `0` (`shellcheck` is skipped on Windows).

**Completion criterion:** Steps 1, 2, and 4 pass (plus Step 3 if voice mode is enabled).

---

## Troubleshooting & Gotchas

- **Windows UIPI:** Non-elevated `windows-bridge.exe` cannot send `SendInput` or receive `WH_KEYBOARD_LL` / `WH_MOUSE_LL` fail-safe events while an elevated window (Task Manager, Admin PowerShell, UAC) has focus.
- **Basalt auto-start exits early:** Inspect `basalt.log` at repo root. On Windows, missing CUDA 13 DLLs are fixed by adding their directories to `[basalt].extra_path`.
- **Linux Double-Esc fail-safe inactive:** Run `sudo usermod -aG input $USER` and re-login so `/dev/input/event*` is readable.
- **Upstream contributions:** Keep machine-local paths (`D:/...`, `/home/...`, `extra_path`) out of git commits to `config.toml` and `basalt/basalt_config.json`.
