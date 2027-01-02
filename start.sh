#!/usr/bin/env bash
# Launch comp-use using defaults from config.toml (auto-runs ./install.sh on first launch).
#
# Examples:
#   ./start.sh                       # start in [app].mode from config.toml
#   ./start.sh --show-config         # print effective config.toml settings and exit
#   ./start.sh --config custom.toml  # use an alternate config file
#   ./start.sh --install             # run ./install.sh explicitly and exit
#   ./start.sh --chat --monitor DP-1 # override mode and monitor
#   ./start.sh --look                # capture one frame and print geometry
#   ./start.sh "Open terminal"       # run a single task
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_BIN="$ROOT/native/target/release/wayland-bridge"
[[ -x "$BRIDGE_BIN" ]] || BRIDGE_BIN="$ROOT/native/wayland-bridge/target/release/wayland-bridge"
HUD_BIN="$ROOT/native/target/release/comp-use-hud"
[[ -x "$HUD_BIN" ]] || HUD_BIN="$ROOT/native/hud-overlay/target/release/comp-use-hud"
CONFIG_FILE=""
SHOW_CONFIG=0
DO_INSTALL=0
DRY_RUN=0
MODE_OVERRIDE=""
TASK=""
BASALT_URL_OVERRIDE=""
HUD_OVERRIDE=""
MONITOR_OVERRIDE=""
HUD_PORT_OVERRIDE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      if [[ $# -lt 2 ]]; then
        echo "[start] Missing value for --config" >&2
        exit 2
      fi
      CONFIG_FILE="$2"
      shift 2
      ;;
    --config=*)
      CONFIG_FILE="${1#*=}"
      shift
      ;;
    --show-config)
      SHOW_CONFIG=1
      shift
      ;;
    --install)
      DO_INSTALL=1
      shift
      ;;
    --voice)
      MODE_OVERRIDE="voice"
      shift
      ;;
    --chat)
      MODE_OVERRIDE="chat"
      shift
      ;;
    --look)
      MODE_OVERRIDE="look"
      shift
      ;;
    --basalt-url)
      if [[ $# -lt 2 ]]; then
        echo "[start] Missing value for $1" >&2
        exit 2
      fi
      BASALT_URL_OVERRIDE="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --hud)
      HUD_OVERRIDE="1"
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --no-hud)
      HUD_OVERRIDE="0"
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --monitor)
      if [[ $# -lt 2 ]]; then
        echo "[start] Missing value for $1" >&2
        exit 2
      fi
      MONITOR_OVERRIDE="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --hud-port)
      if [[ $# -lt 2 ]]; then
        echo "[start] Missing value for $1" >&2
        exit 2
      fi
      HUD_PORT_OVERRIDE="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --backend|--language|--machine|--keybinds|--model|--effort|--temperature|--thinking-temperature|--thinking-mode|--frequency-penalty|--presence-penalty|--repetition-penalty|--penalty-last-n|--reasoning-budget|--max-chain-steps|--canvas-w|--canvas-h|--capture-format|--double-esc-ms|--idle-debounce-s|--task-tail-warmup-s|--rebake-idle-s|--cursor-park|--windows-click|--timeout|--max-turns|--stt-backend|--stt-stream-split|--stt-bin|--stt-tinyasr-model-dir|--stt-lang|--stt-langs|--stt-threads|--stt-beam|--stt-python|--stt-script|--stt-model-dir|--silence-ms|--onset-ms|--preroll-ms|--chunk-ms|--vad-threshold|--future-ms|--semantic-model-dir|--audio|--mic-device|--runs-dir|--save|--tts-backend|--tts-url|--tts-steps|--tts-voice|--tts-ref-audio|--tts-ref-text)
      if [[ $# -lt 2 ]]; then
        echo "[start] Missing value for $1" >&2
        exit 2
      fi
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --grammar|--no-grammar|--dynamic-thinking|--no-dynamic-thinking|--single-event|--mouse-override|--no-mouse-override|--no-idle-compaction|--no-thumbs|--no-voice-prime|--no-semantic|--log|--no-log|--trace|--no-trace|--hud-reasoning|--stt-no-eou|--stt-low-cpu|--tts|--no-tts)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    -*)
      echo "[start] Unknown option: $1" >&2
      exit 2
      ;;
    *)
      if [[ -n "$TASK" ]]; then
        echo "[start] Unexpected extra positional argument: $1" >&2
        exit 2
      fi
      TASK="$1"
      MODE_OVERRIDE="run"
      shift
      ;;
  esac
done

SYS_PYTHON="$(command -v python3)"

CFG_ARGS=()
if [[ -n "$CONFIG_FILE" ]]; then
  CFG_ARGS=(--config "$CONFIG_FILE")
fi

if [[ "$SHOW_CONFIG" -eq 1 ]]; then
  PYTHONPATH="$ROOT/src" "$SYS_PYTHON" -m app.config ${CFG_ARGS[@]+"${CFG_ARGS[@]}"}
  exit 0
fi

if [[ "$DO_INSTALL" -eq 1 ]]; then
  "$ROOT/install.sh"
  exit 0
fi

CFG_MODE="voice"
CFG_MONITOR=""
CFG_BASALT_DIR="$ROOT/basalt"
CFG_BASALT_CONFIG="$ROOT/basalt/basalt_config.json"
CFG_BASALT_URL="http://127.0.0.1:8080"
CFG_BASALT_AUTO_START="1"
CFG_HUD_ENABLED="0"
CFG_HUD_AUTO_LAUNCH="1"
CFG_HUD_PORT="8765"

while IFS='=' read -r key val; do
  case "$key" in
    mode) CFG_MODE="$val" ;;
    monitor) CFG_MONITOR="$val" ;;
    basalt_dir) CFG_BASALT_DIR="$val" ;;
    basalt_config) CFG_BASALT_CONFIG="$val" ;;
    basalt_url) CFG_BASALT_URL="$val" ;;
    basalt_auto_start) CFG_BASALT_AUTO_START="$val" ;;
    hud_enabled) CFG_HUD_ENABLED="$val" ;;
    hud_auto_launch) CFG_HUD_AUTO_LAUNCH="$val" ;;
    hud_port) CFG_HUD_PORT="$val" ;;
  esac
done < <(PYTHONPATH="$ROOT/src" "$SYS_PYTHON" -m app.config ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} --shell)

MODE="${MODE_OVERRIDE:-$CFG_MODE}"
MONITOR="${MONITOR_OVERRIDE:-$CFG_MONITOR}"
BASALT_URL="${BASALT_URL_OVERRIDE:-$CFG_BASALT_URL}"
HUD_ENABLED="${HUD_OVERRIDE:-$CFG_HUD_ENABLED}"
HUD_PORT="${HUD_PORT_OVERRIDE:-$CFG_HUD_PORT}"

if [[ "$DRY_RUN" -eq 0 && ( ! -x "$ROOT/.venv/bin/python" || ! -x "$BRIDGE_BIN" ) ]]; then
  echo "[start] First run detected — running ./install.sh..."
  "$ROOT/install.sh"
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$SYS_PYTHON"
fi

STARTED_BASALT=""
STARTED_HUD=""

cleanup() {
  if [[ -n "$STARTED_HUD" ]]; then
    kill "$STARTED_HUD" 2>/dev/null || true
    wait "$STARTED_HUD" 2>/dev/null || true
  fi
  if [[ -n "$STARTED_BASALT" ]]; then
    kill "$STARTED_BASALT" 2>/dev/null || true
    wait "$STARTED_BASALT" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

basalt_ready() {
  local health
  health="$(curl -sf --max-time 2 "${BASALT_URL%/}/health" 2>/dev/null)" || return 1
  grep -q '"loaded": *true\|"loaded":true' <<<"$health"
}

if [[ "$DRY_RUN" -eq 0 && "$MODE" != "look" ]] && ! basalt_ready; then
  if [[ "$CFG_BASALT_AUTO_START" != "1" ]]; then
    echo "[start] Basalt is not running at $BASALT_URL ([basalt].auto_start = false)." >&2
    exit 1
  fi
  if [[ ! -x "$CFG_BASALT_DIR/run_basalt.sh" ]]; then
    echo "[start] Basalt is not running at $BASALT_URL and $CFG_BASALT_DIR/run_basalt.sh was not found." >&2
    echo "[start] Configure [basalt].dir / [basalt].url in ${CONFIG_FILE:-config.toml / config.local.toml} or see README.md." >&2
    exit 1
  fi
  echo "[start] Starting Basalt..."
  mkdir -p "$CFG_BASALT_DIR/../.cache"
  (cd "$CFG_BASALT_DIR" && exec ./run_basalt.sh serve --config "$CFG_BASALT_CONFIG") > "$ROOT/basalt.log" 2>&1 &
  STARTED_BASALT=$!
  for _ in $(seq 1 60); do
    if basalt_ready; then
      echo "[start] Basalt ready."
      break
    fi
    if ! kill -0 "$STARTED_BASALT" 2>/dev/null; then
      echo "[start] Basalt exited early. Check $ROOT/basalt.log" >&2
      exit 1
    fi
    sleep 2
  done
  if ! basalt_ready; then
    echo "[start] Timed out waiting for Basalt. Check $ROOT/basalt.log" >&2
    exit 1
  fi
fi

if [[ "$DRY_RUN" -eq 0 && "$HUD_ENABLED" == "1" && "$CFG_HUD_AUTO_LAUNCH" == "1" && -x "$HUD_BIN" ]]; then
  HUD_ARGS=(--port "$HUD_PORT")
  if [[ -n "$MONITOR" ]]; then
    HUD_ARGS+=(--monitor "$MONITOR")
  fi
  "$ROOT/start_hud.sh" "${HUD_ARGS[@]}" >/dev/null 2>&1 &
  STARTED_HUD=$!
fi

export PYTHONPATH="$ROOT/src"
if [[ "$MODE" == "run" ]]; then
  "$PYTHON" -m app run "$TASK" ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} "${EXTRA_ARGS[@]}"
else
  "$PYTHON" -m app "$MODE" ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} "${EXTRA_ARGS[@]}"
fi
