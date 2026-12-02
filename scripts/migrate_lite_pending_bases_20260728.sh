#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_ROOT="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
SOURCE_SOCKET="unix:///tmp/xdg-run-1016/docker.sock"
TARGET_SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"
MANIFEST="$ROOT/mica_project/data/swebench_lite_image_manifest.tsv"
PYTHON_TAR="/new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/images/python_3.11-bookworm_linux-amd64.tar"

declare -A wanted=()
declare -A image_by_id=()
declare -A seen=()
ordered_ids=()

for worker in 0 1 2; do
  shard="$QUEUE_ROOT/shards/lite.worker${worker}.txt"
  if [[ -s "$shard" ]]; then
    first_id="$(head -n 1 "$shard")"
    ordered_ids+=("$first_id")
  fi
  while IFS= read -r instance_id; do
    [[ -n "$instance_id" ]] && wanted["$instance_id"]=1
  done <"$shard"
done

while IFS=$'\t' read -r instance_id remote_image _; do
  if [[ -n "${wanted[$instance_id]:-}" ]]; then
    image_by_id["$instance_id"]="$remote_image"
  fi
done < <(tail -n +2 "$MANIFEST")

while IFS= read -r instance_id; do
  [[ -n "$instance_id" ]] && ordered_ids+=("$instance_id")
done < <(cat "$QUEUE_ROOT"/shards/lite.worker*.txt)

if ! DOCKER_HOST="$TARGET_SOCKET" docker image inspect python:3.11-bookworm >/dev/null 2>&1; then
  printf '%s START python:3.11-bookworm from local tar\n' "$(date --iso-8601=seconds)"
  if ionice -c3 nice -n 19 docker --host "$TARGET_SOCKET" load <"$PYTHON_TAR"; then
    printf '%s OK python:3.11-bookworm\n' "$(date --iso-8601=seconds)"
  else
    printf '%s COPY_FAILED python:3.11-bookworm\n' "$(date --iso-8601=seconds)"
  fi
fi

failed=0
for instance_id in "${ordered_ids[@]}"; do
  image="${image_by_id[$instance_id]:-}"
  [[ -z "$image" || -n "${seen[$image]:-}" ]] && continue
  seen["$image"]=1

  if DOCKER_HOST="$TARGET_SOCKET" docker image inspect "$image" >/dev/null 2>&1; then
    printf '%s SKIP target already has %s\n' "$(date --iso-8601=seconds)" "$image"
    continue
  fi
  if ! DOCKER_HOST="$SOURCE_SOCKET" docker image inspect "$image" >/dev/null 2>&1; then
    printf '%s MISSING source image instance=%s image=%s\n' \
      "$(date --iso-8601=seconds)" "$instance_id" "$image"
    failed=1
    continue
  fi

  printf '%s START instance=%s image=%s\n' \
    "$(date --iso-8601=seconds)" "$instance_id" "$image"
  if DOCKER_HOST="$SOURCE_SOCKET" ionice -c3 nice -n 19 docker save "$image" |
      DOCKER_HOST="$TARGET_SOCKET" ionice -c3 nice -n 19 docker load; then
    if DOCKER_HOST="$TARGET_SOCKET" docker image inspect "$image" >/dev/null 2>&1; then
      printf '%s OK instance=%s image=%s\n' \
        "$(date --iso-8601=seconds)" "$instance_id" "$image"
    else
      printf '%s VERIFY_FAILED instance=%s image=%s\n' \
        "$(date --iso-8601=seconds)" "$instance_id" "$image"
      failed=1
    fi
  else
    printf '%s COPY_FAILED instance=%s image=%s\n' \
      "$(date --iso-8601=seconds)" "$instance_id" "$image"
    failed=1
  fi
done

printf '%s COMPLETE failed=%d\n' "$(date --iso-8601=seconds)" "$failed"
exit "$failed"
