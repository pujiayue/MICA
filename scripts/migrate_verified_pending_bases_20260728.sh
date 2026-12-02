#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE_ROOT="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
SOURCE_SOCKET="unix:///tmp/xdg-run-1016/docker.sock"
TARGET_SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"
MANIFEST="$ROOT/mica_project/data/swebench_verified_image_manifest.tsv"
READY_MARKER="$QUEUE_ROOT/verified_bases_staged"
MISSING_LEDGER="$QUEUE_ROOT/records/verified_missing_base_images.tsv"

declare -A wanted=()
declare -A image_by_id=()
declare -A seen=()
ordered_ids=()

mkdir -p "$QUEUE_ROOT/records"

# Put each worker's first case first so all three can start promptly if the
# current short queues finish while the remaining copies are still running.
for worker in 0 1 2; do
  shard="$QUEUE_ROOT/shards/verified.worker${worker}.txt"
  if [[ -s "$shard" ]]; then
    ordered_ids+=("$(head -n 1 "$shard")")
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
done < <(cat "$QUEUE_ROOT"/shards/verified.worker*.txt)

printf 'instance_id\timage\treason\n' >"$MISSING_LEDGER"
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
    printf '%s\t%s\tmissing_from_old_and_new_docker\n' \
      "$instance_id" "$image" >>"$MISSING_LEDGER"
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
      printf '%s\t%s\tverify_failed_after_load\n' \
        "$instance_id" "$image" >>"$MISSING_LEDGER"
      failed=1
    fi
  else
    printf '%s COPY_FAILED instance=%s image=%s\n' \
      "$(date --iso-8601=seconds)" "$instance_id" "$image"
    printf '%s\t%s\tcopy_failed\n' "$instance_id" "$image" >>"$MISSING_LEDGER"
    failed=1
  fi
done

# The marker means every locally available image has been staged. Cases in the
# missing ledger remain eligible and will be recorded as infrastructure
# failures without preventing the rest of the Verified shard from running.
printf 'completed_at=%s\nfailed=%d\nmissing_ledger=%s\n' \
  "$(date --iso-8601=seconds)" "$failed" "$MISSING_LEDGER" >"$READY_MARKER"
printf '%s COMPLETE failed=%d marker=%s\n' \
  "$(date --iso-8601=seconds)" "$failed" "$READY_MARKER"
exit "$failed"
