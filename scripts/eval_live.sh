#!/usr/bin/env bash
# Run the live HTML sandbox E2E evaluation suite against the local Basalt server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYS_PYTHON="$(command -v python3)"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$SYS_PYTHON"

CFG_BASALT_DIR="$ROOT/basalt"
CFG_BASALT_CONFIG="$ROOT/basalt/basalt_config.json"
CFG_BASALT_URL="http://127.0.0.1:8080"
CFG_BASALT_AUTO_START="1"

while IFS='=' read -r key val; do
  case "$key" in
    basalt_dir) CFG_BASALT_DIR="$val" ;;
    basalt_config) CFG_BASALT_CONFIG="$val" ;;
    basalt_url) CFG_BASALT_URL="$val" ;;
    basalt_auto_start) CFG_BASALT_AUTO_START="$val" ;;
  esac
done < <(PYTHONPATH="$ROOT/src" "$SYS_PYTHON" -m app.config --shell)

STARTED_BASALT=""
cleanup() {
  if [[ -n "$STARTED_BASALT" ]]; then
    kill "$STARTED_BASALT" 2>/dev/null || true
    wait "$STARTED_BASALT" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

basalt_ready() {
  local health
  health="$(curl -sf --max-time 2 "${CFG_BASALT_URL%/}/health" 2>/dev/null)" || return 1
  grep -q '"loaded": *true\|"loaded":true' <<<"$health"
}

if ! basalt_ready; then
  if [[ "$CFG_BASALT_AUTO_START" != "1" || ! -x "$CFG_BASALT_DIR/run_basalt.sh" ]]; then
    echo "[eval] Basalt is not running at $CFG_BASALT_URL." >&2
    exit 1
  fi
  echo "[eval] Starting Basalt..."
  (cd "$CFG_BASALT_DIR" && exec ./run_basalt.sh serve --config "$CFG_BASALT_CONFIG") > "$ROOT/basalt.log" 2>&1 &
  STARTED_BASALT=$!
  for _ in $(seq 1 60); do
    if basalt_ready; then
      echo "[eval] Basalt ready."
      break
    fi
    if ! kill -0 "$STARTED_BASALT" 2>/dev/null; then
      echo "[eval] Basalt exited early. Check $ROOT/basalt.log" >&2
      exit 1
    fi
    sleep 2
  done
  if ! basalt_ready; then
    echo "[eval] Timed out waiting for Basalt." >&2
    exit 1
  fi
fi

export PYTHONPATH="$ROOT/src:$ROOT"
exec "$PYTHON" "$ROOT/scripts/eval_live.py" "$@"
