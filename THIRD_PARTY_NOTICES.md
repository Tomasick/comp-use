# Third-Party Notices

This project (`comp-use`) is licensed under the **MIT License** (see [LICENSE](LICENSE)). It does not bundle third-party inference engines, model weights, or upstream source trees; users install them separately under their respective licenses.

## Referenced / External Projects

### FlashCUA
- **Source:** https://github.com/Pranjal2041/FlashCUA
- **License:** Apache License, Version 2.0
- **Role:** Architectural inspiration for the RIL action protocol and computer-use orchestration loop. No upstream `FlashCUA` Python modules are imported by `src/`.
- **Upstream notices from FlashCUA:**
  - `vLLM` (https://github.com/vllm-project/vllm) — Apache License, Version 2.0
  - `PEAR` (https://github.com/mit-han-lab/pear) — see upstream `pear_run/pear/LICENSE` and `pear_run/pear/NOTICE`
  - `Earlybird` / `Moonshine` (https://github.com/sahilmahendrakar/earlybird) — MIT License

### Basalt (Patched via `basalt/patches/`)
- **Source:** https://github.com/jesdga95/basalt (https://basaltllm.com)
- **Base commit:** `65ab75e`
- **License:** MIT License, Copyright (c) 2026 Jesús Gulfo
- **Role:** Required external local VLM inference server queried over HTTP/SSE (`127.0.0.1:8080`). `comp-use` requires a **patched build** of Basalt produced by `./basalt/apply_patches.sh` (see [basalt/PATCHES.md](basalt/PATCHES.md) for the 7 patches and upgrade instructions). Upstream source trees and model weights are not bundled; only `basalt/basalt_config.json`, `basalt/patches/`, `basalt/apply_patches.sh`, and `basalt/PATCHES.md` are included here.

### TinyASR
- **Source:** https://github.com/dkaraush/tinyasr
- **Role:** Primary CPU-only streaming Russian/English STT engine compiled into `native/tinyasr-worker`. Model weights (`en-ru-uk.tzf`, `silero_vad.onnx`, optional `tinylid.bin`) are provided separately by the user.

### mmBERT-small
- **Source:** https://huggingface.co/jhu-clsp/mmBERT-small
- **Role:** Optional backbone used offline by `stt/train/train_router.py` to export a CPU-only INT8 ONNX semantic splitter and goal router (`stt/models/semantic-router/`). Weights are not bundled.

### GigaAM
- **Source:** https://github.com/salute-developers/GigaAM
- **License:** MIT License
- **Role:** Optional legacy CPU-only streaming Russian/English STT used by `stt/worker.py` (installed only with `--with-gigaam` / `-WithGigaam`). Model weights (`gigaam-v4-320ms`) are downloaded separately by the user.

### Silero VAD
- **Source:** https://github.com/snakers4/silero-vad
- **License:** MIT License
- **Role:** Optional CPU-only voice activity detection used by `stt/worker.py`.

### Optional CPU-Only TTS Backends
- **omnivoice.cpp / OmniVoice-GGUF** (https://github.com/ServeurpersoCom/omnivoice.cpp, https://huggingface.co/Serveurperso/OmniVoice-GGUF) — optional CPU-only voice cloning via `libomnivoice.so` (`./install.sh --with-tts`). Weights are downloaded separately.
- **Supertonic 3 ONNX** — optional CPU-only multilingual TTS backend (`0 MB` VRAM). Weights and voice style JSON files are provided separately by the user.

### Qwen4 Model Weights
- **Role:** External vision-language model weights loaded by Basalt. Users download the weights separately and must comply with the model's own license.

## Bundled Visual Assets
- `native/hud-overlay/assets/lain-*.png`: stylized mascot sprites inspired by *Serial Experiments Lain*. Users distributing commercial or official builds should replace these assets with original artwork if required by their legal policy.
