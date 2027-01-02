# Patched Basalt Requirement & Patch Series (`basalt/patches/`)

> **Important:** **`comp-use` requires a patched build of [Basalt](https://github.com/jesdga95/basalt)** (MIT License, Copyright (c) 2026 Jesús Gulfo, base commit **`65ab75e`**). Stock unpatched Basalt is **not** supported — `comp-use` deliberately removes stock fallbacks and relies directly on `CSH2` raw SHM frames, `POST /v1/vision/encode` pre-encoding, `media://` handles, and `--vision resident` for low-latency CUA control.

---

## Summary of the 7 Patches

All changes against upstream `jesdga95/basalt @ 65ab75e` total **53 files (+1,212 / −109 lines)**:

| Patch | Adds / Changes | Key Files | Purpose / Speedup |
| --- | --- | --- | --- |
| `0001-prefill-route-prior.patch` | `--prefill-route-prior` | `src/models/qwen4exp/prefill/kernels*.{cu,inc}`, `routing.cpp`, `options.cpp` | Favors cached/warm MoE experts during continuation prefill to cut PCIe streaming stalls. |
| `0002-vision-resident-and-max-tokens.patch` | `--vision resident`, `--vision-max-tokens` | `src/models/qwen4exp/load/{vision,memory_plan}.cpp`, `vision_geometry.hpp`, `serve/engine/modelfile.py` | Keeps the ViT weights and fixed workspace arena permanently resident in VRAM before expert-cache autosizing (eliminates per-turn `cudaDeviceSynchronize()` and PCIe thrashing). |
| `0003-zero-disk-encm-shm-media-handles.patch` | `ENCM <src> -` mem-only, `mmap`/`shm://`, `media://<handle>` | `src/program/serve/{session_swap,session_engine,media_cache}.{cpp,hpp}`, `serve/engine/{vision,media_file}.py` | Eliminates `.img`/`.part`/`.sve` disk round-trips and duplicate SHA-256 hashing; encoded vision tensors stay inside `MediaCache` addressed by `media://` handles. |
| `0004-zero-stbi-bmp-cshm-cuda-patchify.patch` | Zero-`stbi` BMP/`CSHM` parser, fused CUDA preprocess + patchify (`--vision-unsharp`) | `src/vision/{preprocess.cpp,encoder_cuda.cu,vision_kernels.cu}`, `include/basalt/vision/preprocess.hpp` | Bypasses `stb_image` decoding and performs BGR→RGB, normalization, and patchify directly on GPU via reusable pinned staging buffers. |
| `0005-async-vision-preencode-endpoint.patch` | `POST /v1/vision/encode` | `serve/handler.py`, `serve/engine/vision.py`, `serve/tests/test_vision_preencode.py` | Allows `comp-use` (`FramePreencoder`) to pre-encode settled frames asynchronously before `/v1/chat/completions`, cutting critical-path `media_ms` to `~0.1 ms`. |
| `0006-vision-unsharp-exact-size-fast-path.patch` | `--vision-unsharp` on exact-size GPU patchify fast path | `src/vision/{encoder_cuda.cu,vision_kernels.cu,vision_kernels.cuh}` | Applies optional unsharp mask even when input matches exact ViT canvas dimensions (e.g. `1536×864`, `1280×736`). |
| `0007-csh2-gpu-downscale-stream-all-min-native-think.patch` | `CSH2` (`dst_w`/`dst_h`) GPU downscale, `.cshm` direct refs, `--stream-all-min`, native single-pass `thinking_temperature`, `BASALT_VISION_PROFILE` | `include/basalt/vision/preprocess.hpp`, `src/vision/{preprocess.cpp,encoder_cuda.cu}`, `serve/engine/vision.py`, `serve/{service,service_think}.py`, `src/models/qwen4exp/{cli/options,flags,load/engine_run}.cpp` | Adds `CSH2` 40-byte header for zero-CPU-resize GPU downscaling from full-res captures, `.cshm` direct-path support in Python, `--stream-all-min` prefill streaming threshold override, native single-pass `thinking_temperature` via `think_close`, and optional CUDA-event vision profiling (`BASALT_VISION_PROFILE=1`). |

---

## Quickstart: Clone, Patch, Build

```bash
# 1. Clone upstream Basalt at the tested base commit
git clone https://github.com/jesdga95/basalt.git ./basalt-src
git -C ./basalt-src checkout 65ab75e

# 2. Check and apply all 7 CUA patches
./basalt/apply_patches.sh --check ./basalt-src
./basalt/apply_patches.sh ./basalt-src

# 3. Build Basalt (CUDA/CMake as documented in upstream Basalt README)
cd ./basalt-src
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Then either place/symlink the built Basalt folder under `./basalt/` (keeping `basalt/basalt_config.json`) or point `[basalt].dir` and `[basalt].config` in `config.local.toml` to your patched checkout.

> **Note on Windows:** `native/windows-bridge` currently emits 24-bit BGR BMP frames; patched Basalt still ingests them through the zero-`stbi` CUDA patchify path (`0004`). Linux `wayland-bridge` emits raw `CSH2` `.cshm` frames directly (`capture_format = "cshm"`).

---

## Detailed Notes per Patch

### 0001 — `--prefill-route-prior`
- **Flag:** `--prefill-route-prior <float>` (`0..1000`, recommended `1.0` in `basalt/basalt_config.json`).
- **Files:** `data/flags.toml`, `include/basalt/models/qwen4exp/options.hpp`, `src/models/qwen4exp/prefill/{kernels.cu,kernels_body_entry.inc,kernels_shared.inc,layout.cpp,routing.cpp,state.hpp}`.
- **What it does:** Adds a routing bonus to already-resident/warm MoE experts during continuation prefill chunks so short CUA turns avoid unnecessary PCIe expert swaps.

### 0002 — `--vision resident` & `--vision-max-tokens`
- **Flags:** `"vision": "resident"`, `"vision-max-tokens": 1024` (use `1536` for `1536×864` canvas).
- **Files:** `include/basalt/models/qwen4exp/vision_geometry.hpp`, `src/models/qwen4exp/load/{context.hpp,dispatch.cpp,memory_plan.cpp,vision.cpp}`, `src/models/qwen4exp/serve/{runtime_figures.hpp,vision.cpp}`, `serve/{server.py,start_models.py,engine/modelfile.py,engine/vision_env.py}`.
- **What it does:** Reserves exact ViT weight + activation memory upfront before expert-cache sizing, eliminating dynamic ViT eviction/reload cycles.

### 0003 — Zero-disk `ENCM` mem-only + `media://` handles
- **Protocol:** `ENCM <src> -` over the engine vision pipe; `media://<handle>` URLs resolved directly from `MediaCache`.
- **Files:** `src/program/serve/{media_cache.hpp,session_engine.cpp,session_swap.cpp}`, `serve/engine/{media_file.py,vision.py}`.
- **What it does:** Skips writing encoded embeddings to temporary `.img`/`.sve` files on disk and removes redundant hashing on the local loopback path.

### 0004 — Zero-`stbi` BMP/`CSHM` & fused CUDA patchify
- **Formats:** Uncompressed 24-bit BMP and 32-byte `CSHM` (`0x4D485343`) raw pixel header.
- **Flag:** `--vision-unsharp <float>` (recommended `0.25` for crisp small UI text/icons).
- **Files:** `include/basalt/vision/{encoder_cuda.hpp,preprocess.hpp}`, `src/vision/{encoder_cuda.cu,preprocess.cpp,vision_kernels.cu,vision_kernels.cuh}`, `src/models/qwen4exp/serve/vision.cpp`.
- **What it does:** Reads raw pixels directly into a pinned staging buffer, uploads asynchronously to GPU, and executes `qwen4_patch_rows_k` / `launch_qwen4_resize_patch_rows` on CUDA.

### 0005 — Async `POST /v1/vision/encode`
- **Endpoint:** `POST /v1/vision/encode` accepting `{"model": "...", "url": "<local-path>"}` and returning `{"media_handle": "...", "tokens": ..., "encode_ms": ..., "fit": [w, h]}`.
- **Files:** `serve/handler.py`, `serve/engine/vision.py`, `serve/tests/test_vision_preencode.py`.
- **What it does:** Lets `comp-use` warm `MediaCache` during settle/idle before sending `/v1/chat/completions`. Returning `404`/`405`/`501` is treated as a hard error by `comp-use` (`BasaltError`).

### 0006 — Exact-size `--vision-unsharp` fast path
- **Files:** `src/vision/{encoder_cuda.cu,vision_kernels.cu,vision_kernels.cuh}`.
- **What it does:** Ensures `--vision-unsharp` is also applied on the exact-size GPU patchify path (not only the resize path).

### 0007 — `CSH2` GPU downscale, `--stream-all-min`, native single-pass `thinking_temperature`
- **Format:** 40-byte `CSH2` (`0x32485343`) header (`ShmFrameHeaderV2`) adding explicit `dst_w`, `dst_h` (multiples of 32). Accepted directly as `.cshm` in `serve/engine/vision.py`.
- **Flag:** `--stream-all-min <int>` (optional override for prefill expert-streaming threshold).
- **Serve:** Single-pass native `thinking_temperature` when engine exposes `native_think_phase` and `think_close` token ID (avoids splitting `<think>` and action generation into two Python passes).
- **Profiling:** Set `BASALT_VISION_PROFILE=1` to log CUDA-event breakdowns (`h2d`, `patch`, `vit`, `d2h+host`, `total`).

---

## Re-Patching Future Basalt Updates

When upstream `jesdga95/basalt` releases a newer commit:

1. Test compatibility cleanly without modifying the tree:
   ```bash
   ./basalt/apply_patches.sh --check /path/to/updated-basalt
   ```
2. If all 7 patches apply cleanly, run `./basalt/apply_patches.sh /path/to/updated-basalt`, rebuild, and verify with `./start.sh --chat` + `POST /v1/vision/encode`.
3. If upstream refactored a file and a patch fails:
   - Apply patches one by one (`git apply --check basalt/patches/0001-*.patch`, etc.) to isolate the conflicting patch.
   - Port only that patch's changes using the file list above (every patch is self-contained and small: 3–22 files).
   - Regenerate the series with `git diff` (keep clean `# Patch 000N:` headers without personal emails) and re-verify `basalt/apply_patches.sh --check` on a clean `git archive` of the new base commit.
   - Update `EXPECTED_BASE` in `basalt/apply_patches.sh` and this file.
