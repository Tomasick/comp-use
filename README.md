# comp-use — Skydive in our home

**English** | [Русский](README.ru.md)

## About

**comp-use** is a local vision-based agent for Windows and Linux that sees your screen and controls your desktop.




https://github.com/user-attachments/assets/a9f0f67c-03db-484d-8dc2-926186b3b8d7


https://github.com/user-attachments/assets/04589fd5-8b6b-410a-ae17-998645166532




**Unedited 1× real-time demo** — no speed-up, no cuts, no step-by-step instructions.

> **Prompt:** *"I want to play Path of Exile 2 with a strong, high-damage league starter build that relies on projectiles. Do some real research across Mobalytics and other PoE2 build sites to find the best 3 starter classes/builds, verify them or find matching showcase videos on YouTube (leaving the best videos/tabs open so I can check them out), and write a clean Markdown summary of your top 3 picks with why they're strong to ~/cua-demo/poe2_starters.md. Keep the summary visible when you're done."*

- **85 autonomous turns** in **2m 15s** (`135.7 s`)
- **avg TTFT:** `1039 ms` | **KV-cache hit:** `85.5%` (`913,051 / 1,068,309` tokens)
- **What it did on its own:** searched YouTube → browsed Maxroll's PoE2 tier list → filtered Mobalytics starters by `arrow` → left YouTube showcase tabs open (`Phoenix`, `Fubgun`, `Realm Gaming TV`) → wrote & displayed `~/cua-demo/poe2_starters.md` side-by-side in Kitty.

---

> **Alpha disclaimer:** This project supports **Linux (Hyprland / Wayland)** and **Windows 10/11**. It is pure alpha software — mostly vibe-coded out of curiosity and for the fun of seeing how far a local 12 GB GPU can push real computer use. Expect rough edges and don't treat it as production-ready code.

## Foundations

This project is built on top of two core ideas/tools:

### [Basalt](https://github.com/jesdga95/basalt) *(Patched — Required)*
**`comp-use` requires a patched build of Basalt** (`basalt/patches/0001..0007` on top of upstream commit `65ab75e`, MIT License). Stock unpatched Basalt is **not** supported — all stock fallbacks have been removed so the engine runs strictly on the fast-vision path:
- `--vision resident` + `--vision-max-tokens` (keeps ViT permanently in VRAM with zero expert-cache evictions);
- raw `CSH2` SHM frames (`capture_format = "cshm"`) + zero-`stbi` fused CUDA preprocess/patchify + `--vision-unsharp`;
- zero-disk `ENCM` mem-only encoding with `media://` handles (`MediaCache`);
- mandatory async `POST /v1/vision/encode` pre-encoding (`[basalt].preencode = true`, cutting critical-path `media_ms` to `~0.1 ms`);
- `--prefill-route-prior`, `--stream-all-min`, and native single-pass `thinking_temperature`;
- bounded `>` action chains (`[session].max_chain_steps = 4`, `--max-chain-steps`, or `--single-event` to disable) with async Producer/Consumer SSE execution, inter-step focus-gate probing, and automatic chain-abort on unresponsive UI.

Basalt itself and the model weights are **not** bundled here. Clone upstream Basalt at `65ab75e`, apply our patches with `./basalt/apply_patches.sh <basalt-dir>`, rebuild, and use the template [basalt/basalt_config.json](basalt/basalt_config.json). Full patch breakdown and re-patching guide: [basalt/PATCHES.md](basalt/PATCHES.md).

## Benchmarks (RTX 5070 12 GB, Qwen4-35B-A3B, 32K ctx)

| Stack | Avg TTFT | Min TTFT | KV-Cache Hit | Vision Path |
| --- | --- | --- | --- | --- |
| Stock Basalt baseline *(85-turn demo above)* | `1039 ms` | — | `85.5%` | `BMP` + `vision: dynamic` (disk round-trip) |
| **Patched Basalt (`basalt/patches/0001..0007`) + `cshm` + chains** | **`250–495 ms`** | **`68–80 ms`** | **`93.0–96.5%`** | `CSH2` + `vision: resident` + `POST /v1/vision/encode` (`~0.1 ms` on critical path) |

*(New 1× real-time demo video coming next; numbers above are from real live voice sessions on the same RTX 5070 12 GB setup.)*

### [FlashCUA](https://github.com/Pranjal2041/FlashCUA)
The core computer-use orchestration loop and the compact **RIL** action protocol (`click!`, `type!`, `key!`, `scroll!`, `drag!`, `done!`) are inspired by FlashCUA. This repository is a clean local rebuild adapted specifically for **Basalt + Qwen4** on **Linux (Hyprland / Wayland)** and **Windows 10/11**, with its own modular Python engine, native Rust desktop bridges (`wayland-bridge`, `windows-bridge`, shared `bridge-core`), optional pure-Rust HUD (`comp-use-hud`), and CPU-only voice pipeline.

Additional third-party attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Model & Hardware (Demo Setup)

| Component | Spec |
| --- | --- |
| **VLM** | `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (served by Basalt, `kv: nvfp4`, `max-context: 32768`, `media-cache: true`) |
| **GPU** | NVIDIA GeForce RTX 5070 (12 GB VRAM) |
| **CPU** | AMD Ryzen 5 7500F (12 threads) |
| **RAM** | 32 GB (`30.95 GiB`) |
| **OS / WM** | CachyOS (Linux `7.4.0-5-cachyos`) · Hyprland `0.57.2` (Wayland) *(Windows 10/11 also supported)* |
| **STT (optional)** | CPU-only native Rust [TinyASR](https://github.com/dkaraush/tinyasr) (`en-ru-uk`, Silero VAD, `tinylid`, neural EOU, `0 MB` VRAM); optional CPU ONNX `mmBERT-small` semantic router (`0 MB` VRAM) and optional legacy [GigaAM-v4](https://github.com/salute-developers/GigaAM) (`--with-gigaam`) |

## Installation

### Requirements

#### Common (Linux & Windows)
- **Python 3.12+**
- **Rust** (`rustup` / `cargo`) — builds `bridge-core`, platform bridge (`wayland-bridge` or `windows-bridge`), `tinyasr-worker`, and `comp-use-hud`.
- **Patched [Basalt](https://github.com/jesdga95/basalt)** (`65ab75e` + [basalt/patches/](basalt/patches/), see [basalt/PATCHES.md](basalt/PATCHES.md)) + **Qwen4** `.basalt` weights — stock unpatched Basalt is **not** supported (`POST /v1/vision/encode`, `CSH2` raw SHM frames, `--vision resident`, `--vision-unsharp`, `--prefill-route-prior`, and native single-pass `thinking_temperature` are required).
- *(Optional, voice mode)* **TinyASR** weights (`en-ru-uk.tzf`, `silero_vad.onnx`, optional `tinylid.bin`) in `stt/models/tinyasr/`.
- *(Optional, streaming semantic splitter/goal router)* `model_int8.onnx` + `tokenizer.json` in `stt/models/semantic-router/` (or train locally via `stt/train/train_router.py`; auto-falls back to `committed` mode if absent).
- *(Optional, legacy STT)* **GigaAM-v4** ONNX weights in `stt/models/gigaam-v4-320ms/` (installed only with `--with-gigaam` / `-WithGigaam`).
- *(Optional, CPU-only TTS)* **[omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp)** shared library (`./install.sh --with-tts`) + `Q4_K_M` weights from **[OmniVoice-GGUF](https://huggingface.co/Serveurperso/OmniVoice-GGUF)** in `tts/models/omnivoice/` (`0 MB` VRAM, ~1 GB RAM).

#### Linux (Hyprland / Wayland)
- Wayland compositor supporting `zwlr_screencopy_manager_v1`, `zwlr_virtual_pointer_v1`, `zwp_virtual_keyboard_v1`, and `zwlr_layer_shell_v1`.
- Access to `/dev/input/event*` (user in the `input` group) for the global **Double-Esc** kill switch.
- **PipeWire / PulseAudio** (`parec`, e.g. via `pipewire-pulse`) for voice mode, **`curl`** for Basalt health checks, optional [`uv`](https://docs.astral.sh/uv/) (recommended for faster installs and `./check.py` linters), optional **`wl-clipboard`** (`wl-copy`/`wl-paste`) for fast clipboard paste, and optional **`ffmpeg`** for `--audio` file testing.

#### Windows 10/11
- **PowerShell** and **[`uv`](https://docs.astral.sh/uv/)** (required by `install.ps1`).
- **Visual Studio C++ Build Tools** (MSVC workload) so Cargo can compile `windows-bridge.exe` and `comp-use-hud.exe`.
- *(Optional)* **CUDA 13 DLL folders** added to `[basalt].extra_path` in `config.toml` if `basalt.exe` cannot find them during auto-start.

### Install

```bash
git clone https://github.com/Tomasick/comp-use.git
cd comp-use
```

**Linux (Hyprland / Wayland):**

```bash
./install.sh                  # .venv (aiohttp) + wayland-bridge + tinyasr-worker + comp-use-hud
./install.sh --with-semantic  # also install CPU ONNX deps for optional semantic STT router
./install.sh --with-gigaam    # also install legacy CPU-only GigaAM-v4 + Silero VAD (stt/.venv)
./install.sh --with-tts       # also build CPU-only OmniVoice TTS (libomnivoice.so)
# Additional flags: --skip-hud | --skip-rust
```

**Windows 10/11 (PowerShell):**

```powershell
.\install.ps1                 # .venv (aiohttp, sounddevice) + windows-bridge.exe + tinyasr-worker.exe + comp-use-hud.exe
.\install.ps1 -WithSemantic   # also install CPU ONNX deps for optional semantic STT router
.\install.ps1 -WithGigaam     # also install legacy CPU-only GigaAM-v4 + Silero VAD (stt/.venv)
# Additional flags: -SkipHud | -SkipRust
```

> **Configuration:** Point `[basalt].dir` / `[basalt].config` (or `[basalt].url`) in [config.toml](config.toml) to your Basalt setup.
> To keep personal machine paths out of git, put only the keys you want to override into a gitignored `config.local.toml` — it is **deep-merged** on top of `config.toml` automatically by both `./start.sh` and `.\start.ps1` (override with `--config <path>`).
> Desktop shortcuts live in [keybinds.toml](keybinds.toml) (`[common]` + `[windows]` / `[hyprland]` selected automatically by active OS). Put personal Hyprland binds or overrides into gitignored `keybinds.local.toml` (set any key to `""` to disable an inherited shortcut).
> On Windows, if `basalt.exe` needs extra DLL directories on `PATH`, add them to `[basalt].extra_path = [...]`.
> **Patch Basalt first (required):**
> ```bash
> git clone https://github.com/jesdga95/basalt.git ./basalt-src
> git -C ./basalt-src checkout 65ab75e
> ./basalt/apply_patches.sh ./basalt-src
> cmake -S ./basalt-src -B ./basalt-src/build -DCMAKE_BUILD_TYPE=Release && cmake --build ./basalt-src/build -j
> ```
> Then point `[basalt].dir` / `[basalt].config` in `config.local.toml` (gitignored) to your patched checkout (or keep `basalt/basalt_config.json` with `"vision": "resident"`, `"vision-max-tokens": 1024`, `"vision-unsharp": 0.25`, `"prefill-route-prior": 1.0`, `"expert-profile-save": "../.cache/qwen4-cua.prof"`). See [basalt/PATCHES.md](basalt/PATCHES.md) for patch details and upgrading.
> For voice mode, place `en-ru-uk.tzf`, `silero_vad.onnx`, and optional `tinylid.bin` in `stt/models/tinyasr/` (configurable via `[stt.tinyasr].model_dir`).
> If you opt in to the legacy GigaAM-v4 backend (`--with-gigaam` / `-WithGigaam`), set `backend = "gigaam"` under `[stt]` and place weights in `stt/models/gigaam-v4-320ms/`.

## Usage

### Linux (Hyprland / Wayland)

```bash
./start.sh                                 # launch using defaults from config.toml (or config.local.toml)
./start.sh --show-config                   # print resolved configuration
./start.sh --look                          # test screen capture & monitor geometry
./start.sh --voice --dry-run               # test CPU TinyASR STT + mic without Basalt/HUD
./start.sh --chat --monitor DP-1           # interactive text chat (shared KV session)
./start.sh --voice --monitor DP-1 --hud    # voice mode + Rust HUD overlay
./start.sh "Open terminal and run htop"    # run a single task
./start_hud.sh                             # run the standalone Rust HUD overlay
```

### Windows 10/11 Quick Start

```powershell
.\start.ps1                                # launch using defaults from config.toml (or config.local.toml)
.\start.ps1 --show-config                  # inspect resolved configuration
.\start.ps1 --look                         # test DXGI/GDI capture & monitor geometry (scale=1.0, real DPI in dpi_scale)
.\start.ps1 --voice --dry-run              # test CPU TinyASR + WASAPI mic (auto_convert=True) without Basalt/HUD
.\start.ps1 --chat                         # interactive text chat (auto-starts Basalt with [basalt].extra_path)
.\start.ps1 --voice --hud                  # voice mode + Win32 click-through HUD (WDA_EXCLUDEFROMCAPTURE)
.\start.ps1 "Open Notepad and type hello"  # run a single task
.\start_hud.ps1                            # run the standalone Windows HUD overlay
```

All defaults live in [config.toml](config.toml) (`[app]` incl. `language = "en" | "ru"`, `[platform]` with `backend = "auto" | "hyprland" | "windows"`, `[desktop]` for custom `machine` / `keybinds_file` / `keybinds`, `[basalt]`, `[model]`, `[session]`, `[hud]`, `[stt]` incl. optional `stop_words` / `correction_words`), and any setting can be overridden via CLI flags.

### Safety Controls

- **Double-Esc (`2× Esc` within 450 ms):** instant global abort and release of all held keys/buttons — via `evdev` on Linux (ignores the agent's virtual keyboard) and low-level hooks (`WH_KEYBOARD_LL` / `WH_MOUSE_LL`) on Windows.
- **Voice barge-in:** saying `stop`, `cancel`, `стоп`, `отмена`, `хватит`, or `стой` immediately interrupts the current task.
- **Session reset:** `/reset` in chat or `new session` / `reset session` / `новая сессия` in voice mode.

## How It Works

Everything runs locally with direct IPC and shared/temp BMP ring-buffer frames:

```text
Linux: Hyprland / Wayland (zwlr_screencopy + virtual input + evdev)
Windows: DXGI/GDI capture + SendInput + WH_KEYBOARD_LL / WH_MOUSE_LL
   ↕
native/wayland-bridge  |  native/windows-bridge  (shared native/bridge-core)
   ↕  NDJSON IPC (Unix socket on Linux, loopback TCP + auth on Windows)
src/ (4 strictly layered Python modules)
   ├─ core     (layer 0): RIL parser, 0..1000 coords, GBNF grammar, prompt, 3-level memory
   ├─ adapters (layer 1): async HTTP/SSE Basalt client, desktop IPC, audio (parec/WASAPI), CPU STT
   ├─ engine   (layer 2): AgentSession loop, KV/image-cache history, compaction & rebake
   └─ app      (layer 3): config.toml loader, CLI (run/chat/voice/look), HUD WS server
   ↕  http://127.0.0.1:8080 (CSH2 /dev/shm/*.cshm + POST /v1/vision/encode -> media://)
Patched Basalt (basalt/PATCHES.md · Qwen4-35B-A3B · resident ViT · NVFP4 KV cache)
```

- **Native coordinates (`0..1000 × 0..1000`)** on full-bleed `1536×864` frames (`48×27` ViT tokens, exact `16:9`, 0% resampling inside Basalt).
- **3-level KV/image-cache memory & thumbnails:** append-only prefix across quick tasks, 3-tier history frames (`full -> 512×288 thumb -> collapsed`), VAD screen priming on speech start, epoch compaction every 10 images, idle tail warmup, and background LLM rebake so long sessions stay fast on 12 GB VRAM.
- **Unified run logs:** voice/chat sessions write `runs/<ts>-<mode>/session.json`, `stt.jsonl`, and per-goal folders under `goals/<NNN>-<slug>/` (`goal.json`, `turns.jsonl`, `trace.jsonl`, `dataset.jsonl`, `frames/`).
- **Cursor policy:** defaults to `cursor_park = "direct"` on Hyprland (moves the real cursor cleanly and preserves hover state); `"task"` and `"action"` restore policies are also available.
- **Pure Rust HUD (`native/hud-overlay`):** optional CPU-rendered overlay (`tiny-skia` + `cosmic-text`, 0 MB VRAM) — Wayland layer-shell on Linux and Win32 click-through (`WDA_EXCLUDEFROMCAPTURE`) on Windows — showing cursor, status, and speech pill over WebSocket v1.
- **CPU-only voice pipeline (`0 MB` VRAM):** primary streaming STT runs in native Rust (`native/tinyasr-worker`: TinyASR `en-ru-uk` + Silero VAD + `tinylid` + neural EOU). Optional dual-head `mmBERT-small` INT8 ONNX semantic router (`src/adapters/semantic/`) splits streaming clauses and routes goals on CPU (auto-falls back to `committed` when weights are absent). Legacy Python worker `stt/worker.py` (GigaAM-v4) sets `CUDA_VISIBLE_DEVICES=""` before importing `torch`/`onnxruntime`. Audio uses `parec` on Linux and WASAPI (`sounddevice`) on Windows.

More details: [ARCHITECTURE.md](ARCHITECTURE.md).

## Quality Checks

```bash
./check.py          # Linux: all 12 gates (ruff, basedpyright, vulture, shellcheck, AST/arch guard, configs, unit tests, rust bridge-core/wayland-bridge/tinyasr-worker/comp-use-hud)
python check.py     # Windows: runs all gates (shellcheck skipped; builds/tests windows-bridge)
./check.py --fix    # auto-fix ruff lint/format and re-run
```

## Known Limitations

- **Windows UIPI:** When running non-elevated, `windows-bridge.exe` cannot send `SendInput` events to or receive low-level fail-safe hooks (`WH_KEYBOARD_LL`/`WH_MOUSE_LL`) while an elevated window (Task Manager, Admin PowerShell, UAC) has focus.

## License

MIT License — see [LICENSE](LICENSE).
