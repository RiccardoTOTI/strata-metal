#!/usr/bin/env bash
# Portable start / stop / status / fg / logs launcher for Strata Metal (Qwen4-35B-A3B UD-IQ4_XS + Looped v4 T=3).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

ACTION="${1:-}"
shift || true

DATA_DIR="$REPO_ROOT/models/qwen4-looped-iq4xs"
CONFIG=""
HOST="127.0.0.1"
PORT=""

usage() {
  cat <<EOF
Usage: $0 <start|fg|stop|status|logs> [options]

Commands:
  start      Start Strata Metal OpenAI-compatible server in background and wait until ready
  fg         Run server in the foreground (useful for debugging / tmux)
  stop       Gracefully stop running Strata server (flushes persistent SSD spill cache)
  status     Show running status, endpoint, model ID, and macOS memory pressure
  logs       Tail the engine log file

Options:
  --data-dir <DIR>    Model/config directory (default: <repo>/models/qwen4-looped-iq4xs)
  --config <FILE>     Explicit path to config.json (overrides --data-dir/config.json)
  --host <HOST>       Bind host (default: 127.0.0.1)
  --port <PORT>       Bind port (default: from config.json, or 10101)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --config)   CONFIG="$2"; shift 2 ;;
    --host)     HOST="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -n "$CONFIG" ]] || CONFIG="$DATA_DIR/config.json"

read_cfg_field() {
  local key="$1" fallback="$2"
  if [[ -f "$CONFIG" ]]; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get(sys.argv[2], sys.argv[3]))' "$CONFIG" "$key" "$fallback" 2>/dev/null || echo "$fallback"
  else
    echo "$fallback"
  fi
}

[[ -n "$PORT" ]] || PORT="$(read_cfg_field port 10101)"
MODEL_ID="$(read_cfg_field model_name Qwen4-35B-A3B-UD-IQ4_XS)"
ENGINE_LOG="$(read_cfg_field log "$DATA_DIR/logs/strata.log")"
SRV_LOG="${DATA_DIR}/logs/server-stdout.log"
READY_FILE="${DATA_DIR}/logs/ready.json"

stop_server() {
  pkill -TERM -f "serve\.server.*--config.*${CONFIG}" >/dev/null 2>&1 || true
  pkill -TERM -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1 || true
  for _ in $(seq 1 40); do
    if ! pgrep -f "${REPO_ROOT}/build-q4-metal/strata|serve\.server.*--config.*${CONFIG}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
  done
  pkill -KILL -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1 || true
}

show_status() {
  if pgrep -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1; then
    echo "Status:   RUNNING"
    echo "Base URL: http://${HOST}:${PORT}/v1"
    echo "Model ID: ${MODEL_ID}"
    echo "Config:   ${CONFIG}"
    echo "Log:      ${ENGINE_LOG}"
    if curl -fsS --max-time 2 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "API:      HEALTHY"
    else
      echo "API:      LOADING / UNREACHABLE"
    fi
  else
    echo "Status:   STOPPED"
  fi
  echo ""
  memory_pressure -Q 2>/dev/null || true
}

case "$ACTION" in
  status)
    show_status
    ;;
  stop)
    echo "Stopping Strata Metal server..."
    stop_server
    show_status
    ;;
  logs)
    [[ -f "$ENGINE_LOG" ]] || { echo "No log file yet at $ENGINE_LOG" >&2; exit 1; }
    exec tail -f -n 80 "$ENGINE_LOG"
    ;;
  fg)
    [[ -x "$VENV_PY" ]] || { echo "Missing virtualenv at $VENV_PY. Run setup.sh first." >&2; exit 1; }
    [[ -f "$CONFIG" ]]  || { echo "Missing config at $CONFIG. Run setup.sh first." >&2; exit 1; }
    mkdir -p "$(dirname "$ENGINE_LOG")"
    stop_server
    exec env PYTHONPATH="$REPO_ROOT/terminal" \
      "$VENV_PY" -m serve.server \
      --engine strata \
      --config "$CONFIG" \
      --host "$HOST" \
      --port "$PORT" \
      --no-api-key
    ;;
  start)
    [[ -x "$VENV_PY" ]] || { echo "Missing virtualenv at $VENV_PY. Run setup.sh first." >&2; exit 1; }
    [[ -f "$CONFIG" ]]  || { echo "Missing config at $CONFIG. Run setup.sh first." >&2; exit 1; }
    mkdir -p "$(dirname "$ENGINE_LOG")" "$(dirname "$SRV_LOG")"
    stop_server
    rm -f "$READY_FILE"
    echo "Starting Strata Metal (${MODEL_ID}) on http://${HOST}:${PORT}/v1 ..."
    nohup env PYTHONPATH="$REPO_ROOT/terminal" \
      "$VENV_PY" -m serve.server \
      --engine strata \
      --config "$CONFIG" \
      --host "$HOST" \
      --port "$PORT" \
      --no-api-key \
      --ready-file "$READY_FILE" \
      </dev/null >"$SRV_LOG" 2>&1 &
    disown

    printf "Waiting for Metal engine load"
    for _ in $(seq 1 120); do
      if curl -fsS --max-time 2 "http://${HOST}:${PORT}/v1/models" 2>/dev/null | grep -q "${MODEL_ID}"; then
        echo " ready!"
        show_status
        exit 0
      fi
      printf "."
      sleep 1
    done
    echo " timed out! Check logs: $ENGINE_LOG and $SRV_LOG" >&2
    exit 1
    ;;
  *)
    usage
    exit 1
    ;;
esac
