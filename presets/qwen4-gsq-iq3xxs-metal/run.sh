#!/usr/bin/env bash
# Portable launcher for Qwen4-35B-A3B GSQ-RCO-IQ3_XXS on Strata Metal (T=1, Looped T=2, Looped T=3 Phase-Adaptive).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

ACTION="${1:-}"
shift || true

DATA_DIR="$REPO_ROOT/models/qwen4-gsq-iq3xxs"
MODE="t1"
CONFIG=""
HOST="127.0.0.1"
PORT=""

usage() {
  cat <<EOF
Usage: $0 <start|fg|stop|status|logs> [options]

Commands:
  start      Start Strata Metal OpenAI-compatible server in background and wait until ready
  fg         Run server in foreground
  stop       Gracefully stop running Strata server (flushes persistent SSD spill cache)
  status     Show running status, endpoint, active model, and macOS memory pressure
  logs       Tail engine log

Options:
  --mode <t1|t2|t3>   Config preset to launch (default: t1)
  --data-dir <DIR>    Model/config directory (default: <repo>/models/qwen4-gsq-iq3xxs)
  --config <FILE>     Explicit path to config.json (overrides --mode)
  --host <HOST>       Bind host (default: 127.0.0.1)
  --port <PORT>       Bind port (default: from config, or 10101)

STRATA_METAL_* variables set in the environment override the config for start / fg.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)     MODE="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --config)   CONFIG="$2"; shift 2 ;;
    --host)     HOST="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -n "$CONFIG" ]] || CONFIG="$DATA_DIR/configs/config-${MODE}.json"

read_cfg_field() {
  local key="$1" fallback="$2"
  if [[ -f "$CONFIG" ]]; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get(sys.argv[2], sys.argv[3]))' "$CONFIG" "$key" "$fallback" 2>/dev/null || echo "$fallback"
  else
    echo "$fallback"
  fi
}

[[ -n "$PORT" ]] || PORT="$(read_cfg_field port 10101)"
MODEL_ID="$(read_cfg_field model_name Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS)"
ENGINE_LOG="$(read_cfg_field log "$DATA_DIR/logs/gsq-iq3xxs-${MODE}.log")"
SRV_LOG="${DATA_DIR}/logs/server-${MODE}-stdout.log"
READY_FILE="${DATA_DIR}/logs/ready-${MODE}.json"

# The server applies the config's "env" block on top of its own environment, so a STRATA_METAL_* value set by
# the caller is lost when the config has the same key. Write those values to a derived config and use that one.
apply_env_overrides() {
  local derived changed
  derived="${DATA_DIR}/logs/$(basename "$CONFIG" .json)-env.json"
  changed="$(python3 -c '
import json, os, sys
src, dst = sys.argv[1:]
with open(src) as f:
    cfg = json.load(f)
env = cfg.get("env") or {}
new = {k: os.environ[k] for k in sorted(env)
       if k.startswith("STRATA_METAL_") and os.environ.get(k, "") not in ("", str(env[k]))}
if new:
    cfg["env"] = {**env, **new}
    with open(dst, "w") as f:
        json.dump(cfg, f, indent=2)
    print(", ".join(f"{k}={v} (config: {env[k]})" for k, v in new.items()))
' "$CONFIG" "$derived")"
  if [[ -n "$changed" ]]; then
    echo "Environment overrides: $changed"
    CONFIG="$derived"
  fi
}

stop_server() {
  pkill -TERM -f "serve\.server.*--port.*${PORT}" >/dev/null 2>&1 || true
  pkill -TERM -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1 || true
  for _ in $(seq 1 40); do
    if ! pgrep -f "${REPO_ROOT}/build-q4-metal/strata|serve\.server.*--port.*${PORT}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
  done
  pkill -KILL -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1 || true
}

show_status() {
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    echo "Status:   RUNNING & HEALTHY"
    echo "Base URL: http://${HOST}:${PORT}/v1"
    echo "Health:   $(curl -fsS --max-time 2 "http://${HOST}:${PORT}/health")"
    echo "Config:   ${CONFIG}"
    echo "Log:      ${ENGINE_LOG}"
  elif pgrep -f "${REPO_ROOT}/build-q4-metal/strata" >/dev/null 2>&1; then
    echo "Status:   LOADING (engine process running)"
    echo "Log:      ${ENGINE_LOG}"
  else
    echo "Status:   STOPPED"
  fi
  echo ""
  sysctl vm.swapusage 2>/dev/null || true
  memory_pressure -Q 2>/dev/null || true
}

case "$ACTION" in
  status) show_status ;;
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
    mkdir -p "$(dirname "$ENGINE_LOG")" "$DATA_DIR/logs"
    apply_env_overrides
    stop_server
    exec env PYTHONPATH="$REPO_ROOT/terminal" \
      "$VENV_PY" -m serve.server --engine strata --config "$CONFIG" \
      --host "$HOST" --port "$PORT" --no-api-key
    ;;
  start)
    [[ -x "$VENV_PY" ]] || { echo "Missing virtualenv at $VENV_PY. Run setup.sh first." >&2; exit 1; }
    [[ -f "$CONFIG" ]]  || { echo "Missing config at $CONFIG. Run setup.sh first." >&2; exit 1; }
    mkdir -p "$(dirname "$ENGINE_LOG")" "$(dirname "$SRV_LOG")"
    apply_env_overrides
    stop_server
    rm -f "$READY_FILE"
    echo "Starting Strata Metal (${MODEL_ID}) on http://${HOST}:${PORT}/v1 ..."
    nohup env PYTHONPATH="$REPO_ROOT/terminal" \
      "$VENV_PY" -m serve.server --engine strata --config "$CONFIG" \
      --host "$HOST" --port "$PORT" --no-api-key --ready-file "$READY_FILE" \
      </dev/null >"$SRV_LOG" 2>&1 &
    disown
    printf "Waiting for Metal engine load"
    for _ in $(seq 1 120); do
      if curl -fsS --max-time 2 "http://${HOST}:${PORT}/health" 2>/dev/null | grep -q '"ok"'; then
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
