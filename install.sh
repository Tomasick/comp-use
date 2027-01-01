#!/usr/bin/env bash
# One-command installer for comp-use (Python venv, native Rust binaries, optional CPU STT).
#
# Examples:
#   ./install.sh               # core venv (aiohttp) + Rust binaries + CPU-only STT (stt/.venv)
#   ./install.sh --skip-stt    # skip installing CPU-only GigaAM-v4 + Silero VAD
#   ./install.sh --with-stt    # explicitly install CPU STT (default; kept for compatibility)
#   ./install.sh --skip-hud    # skip building native/hud-overlay
#   ./install.sh --skip-rust   # skip building Rust binaries
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WITH_STT=1
SKIP_HUD=0
SKIP_RUST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-stt)
      WITH_STT=1
      shift
      ;;
    --skip-stt)
      WITH_STT=0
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
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[install] Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

echo "[install] 1/3 Setting up core Python environment (.venv)..."
if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    uv venv "$ROOT/.venv" --python ">=3.12"
  fi
  uv pip install --python "$ROOT/.venv/bin/python" "aiohttp>=3.10"
else
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    python3 -m venv "$ROOT/.venv"
  fi
  "$ROOT/.venv/bin/pip" install --upgrade pip "aiohttp>=3.10"
fi

if [[ "$SKIP_RUST" -eq 0 ]]; then
  echo "[install] 2/3 Building native Rust components..."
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
if [[ "$WITH_STT" -eq 1 ]]; then
  echo "[install] 3/3 Setting up CPU-only STT environment (stt/.venv)..."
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
  echo "[install] 3/3 Skipping CPU STT (--skip-stt)."
fi

if [[ "$WITH_STT" -eq 1 && ! -d "$STT_MODEL_DIR" ]]; then
  echo "[install] Hint: place GigaAM-v4 ONNX weights in stt/models/gigaam-v4-320ms/ for GigaAM STT." >&2
fi
if [[ ! -f "$ROOT/stt/models/tinyasr/en-ru-uk.tzf" ]]; then
  echo "[install] Hint: place en-ru-uk.tzf, silero_vad.onnx, and optional tinylid.bin in stt/models/tinyasr/ for TinyASR." >&2
fi

if ! grep -qx "input" < <(id -nG 2>/dev/null | tr ' ' '\n'); then
  echo "[install] Hint: add your user to the 'input' group (sudo usermod -aG input \$USER) for Double-Esc fail-safe." >&2
fi
if [[ ! -x "$ROOT/basalt/run_basalt.sh" ]]; then
  echo "[install] Hint: external Basalt server not found in ./basalt/. Set [basalt].dir or [basalt].url in config.toml." >&2
fi

echo "[install] Done! Inspect settings with './start.sh --show-config' and launch with './start.sh'."
