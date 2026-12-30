#!/usr/bin/env bash
# Launch the standalone pure-Rust Tactile Hi-Fi HUD overlay (`native/hud-overlay`).
#
# Examples:
#   ./start_hud.sh                         # connect to ws://127.0.0.1:8765/ws
#   ./start_hud.sh --port 9100             # connect to ws://127.0.0.1:9100/ws
#   ./start_hud.sh --ws ws://127.0.0.1:9100/ws
#   ./start_hud.sh --monitor DP-1          # pin to a specific Hyprland output
#   ./start_hud.sh --anchor bottom-right   # initial corner when no hud.json exists
#   ./start_hud.sh --size 96               # override mascot ring diameter (48..180 px)
#   ./start_hud.sh --build                 # rebuild release binary before launch
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$ROOT/native/Cargo.toml"
MANIFEST="$ROOT/native/hud-overlay/Cargo.toml"
HUD_BIN="$ROOT/native/target/release/comp-use-hud"
[[ -x "$HUD_BIN" ]] || HUD_BIN="$ROOT/native/hud-overlay/target/release/comp-use-hud"
PORT="8765"
WS_URL=""
FORCE_BUILD=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="$2"
      shift 2
      ;;
    --ws)
      WS_URL="$2"
      shift 2
      ;;
    --monitor|--anchor|--size)
      PASS_ARGS+=("$1" "$2")
      shift 2
      ;;
    --build)
      FORCE_BUILD=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[start_hud] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$WS_URL" ]]; then
  WS_URL="ws://127.0.0.1:${PORT}/ws"
fi

export COMP_USE_HUD_WS="$WS_URL"

if [[ "$FORCE_BUILD" -eq 1 || ! -x "$HUD_BIN" ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[start_hud] Rust 'cargo' not found in PATH. Install Rust via https://rustup.rs and retry." >&2
    exit 1
  fi
  echo "[start_hud] Building comp-use-hud release binary..."
  if [[ -f "$WORKSPACE" ]]; then
    RUSTFLAGS="-D warnings" cargo build --release --manifest-path "$WORKSPACE" -p comp-use-hud
  else
    RUSTFLAGS="-D warnings" cargo build --release --manifest-path "$MANIFEST"
  fi
fi

if [[ -f "$HOME/.config/hypr/hyprland.conf" ]] && ! grep -q "comp-use-hud" "$HOME/.config/hypr/hyprland.conf"; then
  echo "[start_hud] Hint: add native/hud-overlay/hyprland-hud.conf.example (or hyprland-hud.lua.example) to your Hyprland config to disable fade animations for instant capture hide/show." >&2
fi

exec "$HUD_BIN" --ws "$WS_URL" "${PASS_ARGS[@]}"
