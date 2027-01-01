#!/usr/bin/env bash
# One-command installer for comp-use (Python venv, native Rust binaries, optional CPU extras).
#
# Examples:
#   ./install.sh                  # core venv + wayland-bridge + tinyasr-worker + comp-use-hud
#   ./install.sh --with-semantic  # also install CPU ONNX deps for optional semantic STT router
#   ./install.sh --with-gigaam    # also install legacy CPU-only GigaAM-v4 + Silero VAD (stt/.venv)
#   ./install.sh --with-tts       # also build CPU-only omnivoice.cpp (libomnivoice.so)
#   ./install.sh --skip-hud       # skip building native/hud-overlay
#   ./install.sh --skip-rust      # skip building Rust binaries
#   ./install.sh --skip-stt       # accepted no-op for backward compatibility
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WITH_GIGAAM=0
WITH_SEMANTIC=0
WITH_TTS=0
SKIP_HUD=0
SKIP_RUST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-gigaam|--with-stt)
      WITH_GIGAAM=1
      shift
      ;;
    --with-semantic)
      WITH_SEMANTIC=1
      shift
      ;;
    --with-tts)
      WITH_TTS=1
      shift
      ;;
    --skip-stt)
      WITH_GIGAAM=0
      shift
      ;;
    --skip-hud)
      SKIP_HUD=1
      shift
      ;;
    --skip-rust)
      SKIP_RUST=1
      shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[install] Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

CORE_PKGS=("aiohttp>=3.10")
if [[ "$WITH_SEMANTIC" -eq 1 ]]; then
  CORE_PKGS+=("onnxruntime>=1.20" "tokenizers>=0.20,<1.0" "numpy>=1.26")
fi

echo "[install] 1/3 Setting up core Python environment (.venv)..."
if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    uv venv "$ROOT/.venv" --python ">=3.12"
  fi
  uv pip install --python "$ROOT/.venv/bin/python" "${CORE_PKGS[@]}"
else
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    python3 -m venv "$ROOT/.venv"
  fi
  "$ROOT/.venv/bin/pip" install --upgrade pip "${CORE_PKGS[@]}"
fi

if [[ "$SKIP_RUST" -eq 0 ]]; then
  echo "[install] 2/3 Building native Rust components (wayland-bridge, tinyasr-worker)..."
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[install] Rust 'cargo' not found in PATH." >&2
    echo "[install] Install Rust via https://rustup.rs and re-run ./install.sh." >&2
    exit 1
  fi
  RUSTFLAGS="-D warnings" cargo build --release --manifest-path "$ROOT/native/wayland-bridge/Cargo.toml"
  RUSTFLAGS="-D warnings" cargo build --release --manifest-path "$ROOT/native/tinyasr-worker/Cargo.toml"
  if [[ "$SKIP_HUD" -eq 0 ]]; then
    RUSTFLAGS="-D warnings" cargo build --release --manifest-path "$ROOT/native/hud-overlay/Cargo.toml"
  fi
else
  echo "[install] 2/3 Skipping Rust build (--skip-rust)."
fi

STT_MODEL_DIR="$ROOT/stt/models/gigaam-v4-320ms"
if [[ "$WITH_GIGAAM" -eq 1 ]]; then
  echo "[install] 3/3 Setting up legacy CPU-only GigaAM-v4 STT environment (stt/.venv)..."
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$ROOT/stt/.venv/bin/python" ]]; then
      uv venv "$ROOT/stt/.venv" --python 3.12
    fi
    uv pip install --python "$ROOT/stt/.venv/bin/python" \
      --index-url https://download.pytorch.org/whl/cpu \
      torch torchaudio
    uv pip install --python "$ROOT/stt/.venv/bin/python" -r "$ROOT/stt/requirements.txt"
  else
    if [[ ! -x "$ROOT/stt/.venv/bin/python" ]]; then
      python3 -m venv "$ROOT/stt/.venv"
    fi
    "$ROOT/stt/.venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
    "$ROOT/stt/.venv/bin/pip" install -r "$ROOT/stt/requirements.txt"
  fi
else
  echo "[install] 3/3 Skipping legacy GigaAM-v4 STT (use --with-gigaam to install)."
fi

if [[ ! -f "$ROOT/stt/models/tinyasr/en-ru-uk.tzf" ]]; then
  echo "[install] Hint: place en-ru-uk.tzf, silero_vad.onnx, and optional tinylid.bin in stt/models/tinyasr/ for TinyASR STT." >&2
fi
if [[ "$WITH_GIGAAM" -eq 1 && ! -d "$STT_MODEL_DIR" ]]; then
  echo "[install] Hint: place GigaAM-v4 ONNX weights in stt/models/gigaam-v4-320ms/ for GigaAM STT." >&2
fi
if [[ "$WITH_SEMANTIC" -eq 1 && ! -f "$ROOT/stt/models/semantic-router/model_int8.onnx" ]]; then
  echo "[install] Hint: place model_int8.onnx + tokenizer.json in stt/models/semantic-router/ (or train via stt/train/train_router.py)." >&2
fi

if [[ "$WITH_TTS" -eq 1 ]]; then
  echo "[install] Building optional CPU-only OmniVoice TTS (libomnivoice.so)..."
  TTS_SRC="$ROOT/tts/omnivoice.cpp"
  if [[ ! -d "$TTS_SRC/.git" ]]; then
    mkdir -p "$ROOT/tts/models/omnivoice"
    git clone --recurse-submodules --depth 1 https://github.com/ServeurpersoCom/omnivoice.cpp.git "$TTS_SRC"
  fi
  TTS_PATCH="$ROOT/tts/omnivoice-cpu-unpadded-cfg.patch"
  if [[ -f "$TTS_PATCH" ]] && git -C "$TTS_SRC" apply --check "$TTS_PATCH" 2>/dev/null; then
    git -C "$TTS_SRC" apply "$TTS_PATCH"
  fi
  cmake -S "$TTS_SRC" -B "$TTS_SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DOMNIVOICE_SHARED=ON \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_ROCM=OFF -DGGML_METAL=OFF \
    -DGGML_NATIVE=ON
  cmake --build "$TTS_SRC/build" --parallel "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  if [[ ! -f "$ROOT/tts/models/omnivoice/omnivoice-base-Q4_K_M.gguf" ]]; then
    echo "[install] Hint: place omnivoice-base-Q4_K_M.gguf and omnivoice-tokenizer-Q4_K_M.gguf in tts/models/omnivoice/ (from https://huggingface.co/Serveurperso/OmniVoice-GGUF)." >&2
  fi
fi

if ! grep -qx "input" < <(id -nG 2>/dev/null | tr ' ' '\n'); then
  echo "[install] Hint: add your user to the 'input' group (sudo usermod -aG input \$USER) for Double-Esc fail-safe." >&2
fi
if [[ ! -x "$ROOT/basalt/run_basalt.sh" ]]; then
  echo "[install] Hint: external Basalt server not found in ./basalt/. Set [basalt].dir or [basalt].url in config.local.toml." >&2
fi

echo "[install] Done! Inspect settings with './start.sh --show-config' and launch with './start.sh'."
