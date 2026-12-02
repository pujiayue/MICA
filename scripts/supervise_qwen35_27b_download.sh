#!/usr/bin/env bash
set -uo pipefail

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3.5-27B}"
MODEL_DIR="${MODEL_DIR:-/root/data/data/models}"
HF_BIN="${HF_BIN:-/root/data/mica_runtime/venvs/vllm-server/bin/hf}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/model_downloads/qwen3.5-27b}"
ALLOW_RETIRED_QWEN35_27B="${ALLOW_RETIRED_QWEN35_27B:-0}"
RETRY_SECONDS="${RETRY_SECONDS:-300}"
MAX_WORKERS="${MAX_WORKERS:-8}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
EXPECTED_SHARDS="${EXPECTED_SHARDS:-11}"
LOG="$LOG_ROOT/download.log"
STATUS="$LOG_ROOT/download.status"
PID_FILE="$LOG_ROOT/download.pid"
LOCK_FILE="$LOG_ROOT/download.lock"

mkdir -p "$MODEL_DIR" "$LOG_ROOT"
test -x "$HF_BIN"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another Qwen download supervisor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

shard_count=0
incomplete_count=0
incomplete_bytes=0
free_gib=0
attempt=0

refresh_inventory() {
  shard_count="$(find -L "$MODEL_DIR" -maxdepth 1 -type f \
    -name 'model-*-of-*.safetensors' | wc -l | tr -d ' ')"
  incomplete_count="$(find "$MODEL_DIR/.cache/huggingface/download" -type f \
    -name '*.incomplete' 2>/dev/null | wc -l | tr -d ' ')"
  incomplete_bytes="$(find "$MODEL_DIR/.cache/huggingface/download" -type f \
    -name '*.incomplete' -printf '%s\n' 2>/dev/null | \
    awk '{total += $1} END {printf "%.0f", total + 0}')"
  free_gib="$(df -Pk "$MODEL_DIR" | awk 'NR == 2 {printf "%d", $4 / 1024 / 1024}')"
}

is_complete() {
  (( shard_count == EXPECTED_SHARDS )) &&
    (( incomplete_count == 0 )) &&
    [[ -s "$MODEL_DIR/model.safetensors.index.json" ]] &&
    [[ -s "$MODEL_DIR/tokenizer.json" ]] &&
    [[ -s "$MODEL_DIR/config.json" ]]
}

write_status() {
  local state="$1" note="${2:-}"
  local tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\nrepo=%s\nlocal_dir=%s\nattempt=%s\nshards=%s/%s\nincomplete_files=%s\nincomplete_bytes=%s\nfree_gib=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" "$MODEL_REPO" "$MODEL_DIR" "$attempt" \
    "$shard_count" "$EXPECTED_SHARDS" "$incomplete_count" \
    "$incomplete_bytes" "$free_gib" "$note" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

cleanup() {
  refresh_inventory
  write_status stopped "supervisor exited"
  rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'exit 0' TERM INT

# Qwen3.5-27B was removed from the yingboyun execution plan on 2026-08-27.
# Keep the partial cache intact, but make the legacy entry point fail closed so
# an old cron/nohup command cannot silently resume the retired download.
if [[ "$ALLOW_RETIRED_QWEN35_27B" != 1 ]]; then
  refresh_inventory
  write_status retired \
    "Qwen3.5-27B is retired; set ALLOW_RETIRED_QWEN35_27B=1 only for an explicit future plan change"
  printf '[%s] RETIRED download blocked by current execution plan\n' \
    "$(date -Is)" >> "$LOG"
  trap - EXIT TERM INT
  rm -f "$PID_FILE"
  echo "Qwen3.5-27B is retired from the yingboyun plan; refusing download." >&2
  exit 64
fi

while true; do
  refresh_inventory
  if is_complete; then
    write_status complete "all required model artifacts are present"
    trap - EXIT TERM INT
    rm -f "$PID_FILE"
    exit 0
  fi

  if (( free_gib < MIN_FREE_GIB )); then
    write_status waiting_for_space "requires at least ${MIN_FREE_GIB} GiB free"
    sleep "$RETRY_SECONDS"
    continue
  fi

  attempt=$((attempt + 1))
  write_status downloading "starting or resuming Hugging Face snapshot"
  printf '[%s] DOWNLOAD_ATTEMPT_START attempt=%s shards=%s/%s incomplete=%s bytes=%s\n' \
    "$(date -Is)" "$attempt" "$shard_count" "$EXPECTED_SHARDS" \
    "$incomplete_count" "$incomplete_bytes" >> "$LOG"
  rc=0
  env HF_HUB_DISABLE_XET=0 HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=600 \
    "$HF_BIN" download "$MODEL_REPO" --local-dir "$MODEL_DIR" \
      --max-workers "$MAX_WORKERS" --format quiet >> "$LOG" 2>&1 || rc=$?

  refresh_inventory
  if is_complete; then
    write_status complete "download and completeness gate passed"
    printf '[%s] DOWNLOAD_COMPLETE shards=%s/%s\n' \
      "$(date -Is)" "$shard_count" "$EXPECTED_SHARDS" >> "$LOG"
    trap - EXIT TERM INT
    rm -f "$PID_FILE"
    exit 0
  fi

  write_status retry_wait "download rc=$rc; completeness gate not yet satisfied"
  printf '[%s] DOWNLOAD_RETRY_WAIT rc=%s sleep=%ss shards=%s/%s incomplete=%s bytes=%s\n' \
    "$(date -Is)" "$rc" "$RETRY_SECONDS" "$shard_count" \
    "$EXPECTED_SHARDS" "$incomplete_count" "$incomplete_bytes" >> "$LOG"
  sleep "$RETRY_SECONDS"
done
