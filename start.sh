#!/usr/bin/env bash
# Control script for Muse-Glimmer-1.5-30B Bare-Metal Metal 4.1 + NAX Engine (Native C++20 muse-glimmer-http).
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
if [[ -f "$DIR/.env" ]]; then
  set -a; source "$DIR/.env"; set +a
fi

HOST="${GLIMMER_HOST:-${HOST:-0.0.0.0}}"
PORT="${GLIMMER_PORT:-${PORT:-8128}}"
MAX_CTX="${GLIMMER_MAX_CTX:-${MAX_CTX:-1048576}}"

if [[ -n "${GLIMMER_MODEL_DIR:-}" ]]; then MODEL_DIR="$GLIMMER_MODEL_DIR"
elif [[ -n "${MODEL_DIR:-}" ]]; then MODEL_DIR="$MODEL_DIR"
elif [[ -d "$HOME/models/meta-models/Muse-Glimmer-1.5-30B" ]]; then MODEL_DIR="$HOME/models/meta-models/Muse-Glimmer-1.5-30B"
elif [[ -d "$HOME/models/meta/Muse-Glimmer-1.5-30B" ]]; then MODEL_DIR="$HOME/models/meta/Muse-Glimmer-1.5-30B"
else MODEL_DIR="$HOME/models/Muse-Glimmer-1.5-30B"; fi

if [[ -n "${GLIMMER_DFLASH_DIR:-}" ]]; then DFLASH_DIR="$GLIMMER_DFLASH_DIR"
elif [[ -n "${DRAFT_DIR:-}" ]]; then DFLASH_DIR="$DRAFT_DIR"
elif [[ -d "$HOME/models/meta-models/Muse-Glimmer-1.5-30B-assistant" ]]; then DFLASH_DIR="$HOME/models/meta-models/Muse-Glimmer-1.5-30B-assistant"
elif [[ -d "$HOME/models/meta/Muse-Glimmer-1.5-30B-assistant" ]]; then DFLASH_DIR="$HOME/models/meta/Muse-Glimmer-1.5-30B-assistant"
else DFLASH_DIR="$HOME/models/Muse-Glimmer-1.5-30B-assistant"; fi

PYTHON_BIN="${GLIMMER_PYTHON:-${DIR}/.venv/bin/python}"
HTTP_BIN="${DIR}/build/muse-glimmer-http"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

export GLIMMER_PYTHON="$PYTHON_BIN"

usage() {
  cat <<USAGE
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / GLIMMER_MODEL_DIR   Target BF16 model directory (default: auto-detected)
  DRAFT_DIR / GLIMMER_DFLASH_DIR  DFlash-2 assistant directory (default: auto-detected)
  HOST / GLIMMER_HOST             Bind host (default: 0.0.0.0)
  PORT / GLIMMER_PORT             Bind port (default: 8128)
  MAX_CTX / GLIMMER_MAX_CTX       Max context per slot up to 1048576 (default: 1048576)
  GLIMMER_KV_POOL_TOK             Elastic Global KV pool tokens (auto: 2097152 on >=256G Ultra = 26 GiB lazy virtual)
  GLIMMER_SLOTS                   Concurrent slots 1..64 on Elastic KV Pool (auto: 64 Ultra / 16 Max)
  GLIMMER_C8_MAX_B                Max verify tokens for c5..c8 bursts (default: 64)
  GLIMMER_C16_MAX_B               Max verify tokens for c9..c16 bursts (default: 96 Ultra / 64 Max)
  GLIMMER_C32_MAX_B               Max verify tokens for c17..c32 bursts (default: 128 Ultra / 64 Max)
  GLIMMER_C64_MAX_B               Max verify tokens for c33..c64 bursts (default: 256 Ultra / 64 Max)
  GLIMMER_DF_K                    Draft length per cycle 1..15 (default: 15)
  GLIMMER_DISABLE_DFLASH          Set to 1 to disable DFlash-2 speculation
  GLIMMER_TARGET_SK               Target NAX Split-K (auto: 4 on Ultra, 2 on Max)
  GLIMMER_Q4_SK                   DFlash-2 Q4_0 NAX Split-K (auto: 6 on Ultra, 4 on Max)
  GLIMMER_CATERPILLAR             Enable B<=32 Caterpillar Speculative Tree (default: 1)
  GLIMMER_BAYES_PRUNE             Enable Wald-identity Bayes Geometry Pruner (default: 1)
  GLIMMER_NGRAM                   Enable Zero-Cost 6-Gram Prompt/History Hybrid (default: 1)
USAGE
}

ensure_env() {
  if [[ ! -d "$DIR/.venv" && -z "${GLIMMER_PYTHON:-}" ]]; then
    uv sync
  fi
  if [[ ! -x "$HTTP_BIN" ]]; then
    echo "Building muse-glimmer-http..."
    if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
    make -j4 http
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_run() {
  ensure_env
  exec "$HTTP_BIN" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" \
    --repo-dir "$DIR" "$@"
}

cmd_start() {
  if url_ready; then echo "muse-glimmer-1.5-metal already running at ${URL}"; return 0; fi
  ensure_env
  nohup /usr/sbin/taskpolicy -a -t 0 -l 0 /usr/bin/caffeinate -dims "$HTTP_BIN" \
    --host "$HOST" --port "$PORT" \
    --model-dir "$MODEL_DIR" \
    --dflash-dir "$DFLASH_DIR" \
    --max-ctx "$MAX_CTX" \
    --repo-dir "$DIR" "$@" \
    </dev/null >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then echo "muse-glimmer-1.5-metal ready at ${URL}"; return 0; fi
    sleep 0.25
  done
  echo "ERROR: muse-glimmer-1.5-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && pkill -TERM -P "$pid" 2>/dev/null || true
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "${1:-}" in
  -h|--help|help) usage ;;
  start) shift; cmd_start "$@" ;;
  stop) cmd_stop ;;
  restart) shift; cmd_stop; cmd_start "$@" ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run) shift; cmd_run "$@" ;;
  *) usage >&2; exit 2 ;;
esac
