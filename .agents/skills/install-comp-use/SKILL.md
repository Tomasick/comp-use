---
name: install-comp-use
description: >-
  Install, configure, and verify comp-use on Linux (Hyprland/Wayland) or
  Windows 10/11. Use when setting up the repository, wiring external Basalt
  and Qwen4 weights, configuring TinyASR / optional semantic router / legacy
  GigaAM-v4 STT, or diagnosing install/startup failures.
---

# Installing `comp-use`

Runbook for bringing `comp-use` from a fresh clone to a verified local setup on **Linux (Hyprland / Wayland)** or **Windows 10/11**.

## What Is Bundled vs External

- **Bundled:** Python harness (`src/`), Rust desktop bridges (`native/wayland-bridge`, `native/windows-bridge`, shared `native/bridge-core`), native Rust CPU STT worker (`native/tinyasr-worker`), optional Rust HUD (`native/hud-overlay`), legacy CPU STT worker (`stt/worker.py`), and template configs (`config.toml`, `basalt/basalt_config.json`).
- **External (user-provided, patched required):** **Patched [Basalt](https://github.com/jesdga95/basalt)** (`65ab75e` + `basalt/patches/0001..0007`, applied via `./basalt/apply_patches.sh` — see `basalt/PATCHES.md`) + **Qwen4** `.basalt` weights. Stock unpatched Basalt is **not** supported.
- **Optional (voice mode):** **TinyASR** weights (`en-ru-uk.tzf`, `silero_vad.onnx`, optional `tinylid.bin`) in `stt/models/tinyasr/`.
- **Optional (semantic STT router):** `model_int8.onnx` + `tokenizer.json` in `stt/models/semantic-router/`.
- **Optional (legacy STT):** **GigaAM-v4** ONNX weights in `stt/models/gigaam-v4-320ms/` (installed only with `--with-gigaam` / `-WithGigaam`).
- **Optional (CPU-only TTS):** **omnivoice.cpp** shared library (`./install.sh --with-tts`) + `omnivoice-base-Q4_K_M.gguf` and `omnivoice-tokenizer-Q4_K_M.gguf` in `tts/models/omnivoice/`.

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
  ./install.sh                  # .venv (aiohttp) + wayland-bridge + tinyasr-worker + comp-use-hud
  # Optional flags: --with-semantic | --with-gigaam | --with-tts | --skip-hud | --skip-rust
  ```
- **Windows (PowerShell):**
  ```powershell
  .\install.ps1                 # .venv (aiohttp, sounddevice) + windows-bridge.exe + tinyasr-worker.exe + comp-use-hud.exe
  # Optional flags: -WithSemantic | -WithGigaam | -SkipHud | -SkipRust
  ```

> **VRAM guardrail:** When `--with-gigaam` / `-WithGigaam` is used, `stt/.venv` MUST install **CPU-only** PyTorch (`--index-url https://download.pytorch.org/whl/cpu`; pinned `torch>=2.6,<2.10` `torchaudio>=2.6,<2.10` on Windows). Never let `pip`/`uv` replace it with a CUDA wheel — all 12 GB VRAM must stay free for Basalt.

**Completion criterion:**
- `.venv` exists with core dependencies installed (plus CPU ONNX semantic deps if requested).
- Release binaries built with `RUSTFLAGS="-D warnings"` and exit code `0` (`wayland-bridge` or `windows-bridge.exe`, `tinyasr-worker`, plus `comp-use-hud` unless skipped).
- `stt/.venv` exists if `--with-gigaam` / `-WithGigaam` was explicitly requested.

---

## Step 3 — Patch & Configure External Basalt & Qwen4

1. Check whether patched Basalt is already serving at `http://127.0.0.1:8080/health` and returns `"loaded": true`.
2. If not built yet, clone upstream Basalt at commit `65ab75e`, apply all 7 CUA patches, and rebuild (details in `basalt/PATCHES.md`):
   ```bash
   git clone https://github.com/jesdga95/basalt.git ./basalt-src
   git -C ./basalt-src checkout 65ab75e
   ./basalt/apply_patches.sh ./basalt-src
   cmake -S ./basalt-src -B ./basalt-src/build -DCMAKE_BUILD_TYPE=Release && cmake --build ./basalt-src/build -j
   ```
3. **Ask the user** for the real path to their patched Basalt directory and Qwen4 `.basalt` weights (never invent paths), then configure:
   - **`config.local.toml` (gitignored):**
     - `[basalt].dir` — directory containing `run_basalt.sh` (Linux) or `bin/basalt.exe` (Windows).
     - `[basalt].config` — path to `basalt_config.json` (defaults to `"basalt/basalt_config.json"`).
     - Keep `[basalt].preencode = true` and `[session].capture_format = "cshm"` (stock Basalt fallbacks are removed).
     - If Basalt runs on another host/port or is managed manually, set `[basalt].url` and `auto_start = false`.
     - **Windows CUDA DLLs:** if `basalt.exe` fails to load CUDA 13 DLLs during auto-start, add those DLL directories to `[basalt].extra_path = [...]`.
   - **`basalt/basalt_config.json`:**
     - Update `"model"` to the actual `.basalt` weights path (keep local overrides out of git).
     - Preserve these required keys: `"media-cache": true`, `"grammar": true`, `"gbnf-grammar": "on"`, `"vision": "resident"`, `"vision-max-tokens": 1024` (or `1536` for `1536×864`), `"vision-unsharp": 0.25`, and `"prefill-route-prior": 1.0`.
     - Enabled by default: `"expert-profile-save": "../.cache/qwen4-cua.prof"` persists and updates the MoE expert-cache profile across restarts (`.cache/` is auto-created by the launcher).
   - **`keybinds.local.toml` (optional, gitignored):** add machine-specific Hyprland binds or override defaults from `keybinds.toml`.

**Completion criterion:** `config.toml` and `basalt/basalt_config.json` reference verified existing paths (or a live `[basalt].url` returning `"loaded": true`).

---

## Step 4 — Optional Voice Mode (TinyASR / Semantic Router / Legacy GigaAM-v4)

Skip this step if the user only needs `--chat` / single-task mode.

- **Primary STT (`backend = "tinyasr"`):** confirm `en-ru-uk.tzf`, `silero_vad.onnx`, and optional `tinylid.bin` exist in `stt/models/tinyasr/` (or update `[stt.tinyasr].model_dir`).
- **Optional semantic router (`stream_split = "semantic"`):** confirm `model_int8.onnx` + `tokenizer.json` exist in `stt/models/semantic-router/` (otherwise the app falls back cleanly to `"committed"`).
- **Optional legacy GigaAM-v4 (`--with-gigaam` / `-WithGigaam`):** set `backend = "gigaam"`, place weights in `stt/models/gigaam-v4-320ms/`, and keep `[stt.gigaam].python = "auto"`.

**Completion criterion:** Configured `[stt.tinyasr].model_dir` (or `[stt.gigaam].model_dir`) exists on disk, or voice mode is explicitly deferred.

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
