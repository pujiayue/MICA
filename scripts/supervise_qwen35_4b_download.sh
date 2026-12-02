#!/usr/bin/env bash
set -uo pipefail

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3.5-4B}"
MODEL_DIR="${MODEL_DIR:-/root/data/models/Qwen3.5-4B}"
HF_BIN="${HF_BIN:-/root/data/mica_runtime/venvs/vllm-server/bin/hf}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/model_downloads/qwen3.5-4b}"
RETRY_SECONDS="${RETRY_SECONDS:-300}"
MAX_WORKERS="${MAX_WORKERS:-8}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
EXPECTED_SHARDS="${EXPECTED_SHARDS:-2}"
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
    -name 'model.safetensors-*-of-*.safetensors' | wc -l | tr -d ' ')"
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
    [[ -s "$MODEL_DIR/config.json" ]] &&
    python3 - "$MODEL_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = {
    "model.safetensors-00001-of-00002.safetensors":
        "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors":
        "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
config = json.loads((root / "config.json").read_text(encoding="utf-8"))
text = config.get("text_config", {})
assert config.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
assert config.get("model_type") == "qwen3_5"
assert text.get("hidden_size") == 2560
assert text.get("num_hidden_layers") == 32
index = json.loads(
    (root / "model.safetensors.index.json").read_text(encoding="utf-8")
)
assert set(index.get("weight_map", {}).values()) == set(expected)
for name, digest in expected.items():
    sha = hashlib.sha256()
    with (root / name).open("rb") as source:
        while block := source.read(16 * 1024 * 1024):
            sha.update(block)
    value = sha.hexdigest()
    assert value == digest, (name, value, digest)
PY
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
