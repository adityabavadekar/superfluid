#!/bin/sh
# Start superfluid-server and superfluid-client together for local development.
# Env overrides:
#   SUPERFLUID_PORT=8787
#   SUPERFLUID_BACKEND=mock|pool|local|groq|gemini   (default: mock)
#   SUPERFLUID_PROVIDERS=config/providers.json       (optional pool config)
#   SUPERFLUID_ENDPOINT=http://127.0.0.1:11434/v1/chat/completions
#   SUPERFLUID_MODEL=...                             (optional override per backend)
#   SUPERFLUID_DECISION_MS=500
#   SUPERFLUID_ARM=1                                 (arms BOTH input and OS shell skills)
#   SUPERFLUID_LIVE_MIC=1                            (opt-in laptop PipeWire mic listener; $0 default OFF)
# Extra args are forwarded to superfluid-client (--arm-input enables both input & shell; --live-mic enables laptop mic).
set -eu
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi
PORT="${SUPERFLUID_PORT:-8787}"
BACKEND="${SUPERFLUID_BACKEND:-mock}"
ENDPOINT="${SUPERFLUID_ENDPOINT:-http://127.0.0.1:11434/v1/chat/completions}"
DECISION_MS="${SUPERFLUID_DECISION_MS:-500}"
SERVER_ARGS=""
CLIENT_ARGS=""
LIVE_MIC="${SUPERFLUID_LIVE_MIC:-0}"
OVERLAY="${SUPERFLUID_OVERLAY:-1}"
ARM="${SUPERFLUID_ARM:-${SUPERFLUID_ARM_SHELL:-0}}"
for arg in "$@"; do
  if [ "$arg" = "--arm-input" ]; then
    ARM=1
    CLIENT_ARGS="$CLIENT_ARGS $arg"
  elif [ "$arg" = "--live-mic" ]; then
    LIVE_MIC=1
  elif [ "$arg" = "--no-mic" ]; then
    LIVE_MIC=0
  elif [ "$arg" = "--no-overlay" ]; then
    OVERLAY=0
  else
    CLIENT_ARGS="$CLIENT_ARGS $arg"
  fi
done
if [ -n "${SUPERFLUID_PROVIDERS:-}" ]; then
  SERVER_ARGS="$SERVER_ARGS --providers $SUPERFLUID_PROVIDERS"
fi
LOCAL_MODEL="hf.co/mradermacher/MAI-UI-2B-GGUF:Q4_K_M"
if [ -n "${SUPERFLUID_MODEL:-}" ]; then
  LOCAL_MODEL="$SUPERFLUID_MODEL"
  SERVER_ARGS="$SERVER_ARGS --model $SUPERFLUID_MODEL"
elif [ "$BACKEND" = "local" ]; then
  SERVER_ARGS="$SERVER_ARGS --model $LOCAL_MODEL"
fi
if [ "$BACKEND" = "local" ]; then
  case "$ENDPOINT" in
    *:11434*|*/api/chat*)
      OLLAMA_BASE=$(printf '%s' "$ENDPOINT" | sed -E 's#(https?://[^/]+).*#\1#')
      if ! TAGS_JSON=$(curl -sf --max-time 2 "$OLLAMA_BASE/api/tags" 2>/dev/null); then
        printf 'Error: local Ollama endpoint (%s) is not reachable.\n' "$OLLAMA_BASE" >&2
        printf 'Start Ollama (`ollama serve`) and download the Hugging Face model first:\n' >&2
        printf '  ollama pull %s\n' "$LOCAL_MODEL" >&2
        printf 'Or run with cloud pool instead: SUPERFLUID_BACKEND=pool ./scripts/dev.sh\n' >&2
        exit 1
      fi
      case "$TAGS_JSON" in
        *"$LOCAL_MODEL"*) ;;
        *)
          printf 'Error: local model "%s" is not downloaded in Ollama.\n' "$LOCAL_MODEL" >&2
          printf 'Download it from Hugging Face first:\n' >&2
          printf '  ollama pull %s\n' "$LOCAL_MODEL" >&2
          exit 1
          ;;
      esac
      ;;
  esac
fi
if [ "$ARM" = "1" ]; then
  SERVER_ARGS="$SERVER_ARGS --arm-shell"
  case " $CLIENT_ARGS " in
    *" --arm-input "*) ;;
    *) CLIENT_ARGS="$CLIENT_ARGS --arm-input" ;;
  esac
fi

uv run cargo build --workspace --locked

# shellcheck disable=SC2086
target/debug/superfluid-server \
  --port "$PORT" \
  --backend "$BACKEND" \
  --endpoint "$ENDPOINT" \
  --decision-ms "$DECISION_MS" \
  $SERVER_ARGS &
SERVER_PID=$!
MIC_PID=""
OVERLAY_PID=""
cleanup() {
  [ -n "$MIC_PID" ] && kill "$MIC_PID" 2>/dev/null || true
  [ -n "$OVERLAY_PID" ] && kill "$OVERLAY_PID" 2>/dev/null || true
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 0.4

mkdir -p logs
printf '{"unix_ms":%s,"component":"dev_sh","event":"LAUNCHER_START","backend":"%s","port":%s,"armed":%s,"live_mic":%s,"overlay":%s,"has_deepgram":%s,"has_sarvam":%s}\n' \
  "$(date +%s%3N)" "$BACKEND" "$PORT" "$ARM" "$LIVE_MIC" "$OVERLAY" \
  "$([ -n "${DEEPGRAM_API_KEY:-}" ] && echo true || echo false)" \
  "$([ -n "${SARVAM_API_KEY:-}" ] && echo true || echo false)" >> logs/services.jsonl

if [ "$OVERLAY" = "1" ] && [ -f /usr/lib/libgtk4-layer-shell.so.0 ] && command -v /usr/bin/python3 >/dev/null 2>&1; then
  LD_PRELOAD=/usr/lib/libgtk4-layer-shell.so.0 /usr/bin/python3 scripts/overlay_hud.py --server "http://127.0.0.1:$PORT" &
  OVERLAY_PID=$!
fi

if [ "$LIVE_MIC" = "1" ]; then
  uv run python scripts/live_mic.py --server "http://127.0.0.1:$PORT" &
  MIC_PID=$!
else
  printf 'Laptop mic  OFF (pass --live-mic to enable hands-free Deepgram Flux)\n'
fi

# shellcheck disable=SC2086
target/debug/superfluid-client --server "http://127.0.0.1:$PORT" $CLIENT_ARGS
