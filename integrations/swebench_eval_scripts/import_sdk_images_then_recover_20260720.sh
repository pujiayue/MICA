#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGES="$ROOT/openhands_swebench_lite/config/swebench_lite_test_299_generation_recovery_235_20260720.images.txt"
LOG_DIR="$ROOT/openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery/logs"
LOG="$LOG_DIR/import_images_then_recover_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

SRC_DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
DST_DOCKER_HOST="unix:///tmp/xdg-run-1016-sdk/docker.sock"

{
  echo "started_at=$(date -Is)"
  echo "images=$IMAGES"
  echo "image_count=$(wc -l < "$IMAGES")"
  echo "src=$SRC_DOCKER_HOST"
  echo "dst=$DST_DOCKER_HOST"
} | tee -a "$LOG"

missing=0
while IFS= read -r image; do
  [[ -n "$image" ]] || continue
  if ! DOCKER_HOST="$DST_DOCKER_HOST" XDG_RUNTIME_DIR=/tmp/xdg-run-1016-sdk docker image inspect "$image" >/dev/null 2>&1; then
    missing=$((missing + 1))
  fi
done < "$IMAGES"
echo "missing_in_sdk_before=$missing" | tee -a "$LOG"

if [[ "$missing" -gt 0 ]]; then
  echo "[import] streaming docker save/load $(date -Is)" | tee -a "$LOG"
  DOCKER_HOST="$SRC_DOCKER_HOST" XDG_RUNTIME_DIR=/tmp/xdg-run-1016 \
    docker save $(tr '\n' ' ' < "$IMAGES") \
    | DOCKER_HOST="$DST_DOCKER_HOST" XDG_RUNTIME_DIR=/tmp/xdg-run-1016-sdk docker load \
    2>&1 | tee -a "$LOG"
fi

echo "[import] verifying SDK images $(date -Is)" | tee -a "$LOG"
missing_after=0
while IFS= read -r image; do
  [[ -n "$image" ]] || continue
  if ! DOCKER_HOST="$DST_DOCKER_HOST" XDG_RUNTIME_DIR=/tmp/xdg-run-1016-sdk docker image inspect "$image" >/dev/null 2>&1; then
    echo "MISSING_AFTER $image" | tee -a "$LOG"
    missing_after=$((missing_after + 1))
  fi
done < "$IMAGES"
echo "missing_in_sdk_after=$missing_after" | tee -a "$LOG"
if [[ "$missing_after" -ne 0 ]]; then
  exit 1
fi

echo "[recover] launching generation recovery $(date -Is)" | tee -a "$LOG"
bash "$ROOT/openhands_swebench_lite/scripts/run_official_299_generation_recovery_20260720.sh" 2>&1 | tee -a "$LOG"
