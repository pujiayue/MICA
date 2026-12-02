#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/MICA/code_ready}"
IMAGE_DIR="${IMAGE_DIR:-/root/data/swebench_lite_official_images}"
MANIFEST="${MANIFEST:-$ROOT/data/swebench_lite_image_manifest.tsv}"
PRELOAD_SCRIPT="$ROOT/scripts/server_preload_swebench_lite_images.sh"
PREBUILD_SCRIPT="$ROOT/scripts/prebuild_loaded_swebench_lite.sh"
PERSIST_SCRIPT="$ROOT/scripts/persist_swebench_lite_agent_images.sh"
DEPS_ARCHIVE="$IMAGE_DIR/.prebuild_dependencies/openhands_prebuild_dependencies_amd64.tar.gz"
BUILDER_IMAGE="ghcr.io/openhands/eval-builder:unknown"
BUILDER_ARCHIVE="$IMAGE_DIR/.prebuild_dependencies/openhands_eval_builder_unknown_amd64.tar.gz"
BATCH_SIZE="${BATCH_SIZE:-1}"
PREBUILD_WORKERS="${PREBUILD_WORKERS:-$BATCH_SIZE}"
IDLE_SECONDS="${IDLE_SECONDS:-30}"
RESTORE_DURABLE="${RESTORE_DURABLE:-0}"
PRUNE_DURABLE_LOADED="${PRUNE_DURABLE_LOADED:-1}"
PRUNE_SELECTED_AFTER_ARCHIVE="${PRUNE_SELECTED_AFTER_ARCHIVE:-0}"
PRUNE_BUILD_CACHE="${PRUNE_BUILD_CACHE:-0}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/swebench_lite_prebuild}"
LOG="$LOG_ROOT/rolling_supervisor.log"
STATUS="$LOG_ROOT/rolling_supervisor.status"
PID_FILE="$LOG_ROOT/rolling_supervisor.pid"
LOCK_FILE="$LOG_ROOT/rolling_supervisor.lock"
DOCKER_OPERATION_LOCK="${DOCKER_OPERATION_LOCK:-$LOG_ROOT/docker-operation.lock}"
DOCKER_PRIORITY_DIR="${DOCKER_PRIORITY_DIR:-$LOG_ROOT/baseline-docker-priority}"
DOCKER_PRIORITY_POLL_SECONDS="${DOCKER_PRIORITY_POLL_SECONDS:-2}"
SDK_DOCKERFILE="$ROOT/integrations/openhands-benchmarks/vendor/software-agent-sdk/openhands-agent-server/openhands/agent_server/docker/Dockerfile"
DOCKERFILE_HASH="$(sha256sum "$SDK_DOCKERFILE" | awk '{print substr($1, 1, 7)}')"
EXPECTED_PREFIX="${IMAGE_TAG_PREFIX:-unknown-$DOCKERFILE_HASH}"

mkdir -p "$LOG_ROOT" "$IMAGE_DIR/.rolling_prebuild" "$DOCKER_PRIORITY_DIR"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  DOCKER_HOST="$(tr '\0' '\n' </proc/1/environ | sed -n 's/^DOCKER_HOST=//p' | head -1)"
fi
if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && DOCKER_HOST="unix://$docker_socket"
fi
DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
export DOCKER_HOST DOCKER_API_VERSION
export IMAGE_TAG_PREFIX="$EXPECTED_PREFIX"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"
}

write_status() {
  local state="$1" official="${2:-0}" prebuilt="${3:-0}" pending="${4:-0}" archives="${5:-0}" note="${6:-}"
  local tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\nofficial_loaded=%s\nprebuilt=%s\ndurable_prebuilt=%s\npending_loaded=%s\narchives=%s\ntotal=300\nbatch_size=%s\nprebuild_workers=%s\npid=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$official" "$prebuilt" "${durable_count:-0}" "$pending" "$archives" "$BATCH_SIZE" "$PREBUILD_WORKERS" "$$" "$note" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

baseline_priority_active() {
  local marker marker_pid marker_boot current_boot
  current_boot="$(cat /proc/sys/kernel/random/boot_id)"
  shopt -s nullglob
  for marker in "$DOCKER_PRIORITY_DIR"/*.wait; do
    marker_pid="$(sed -n 's/^pid=//p' "$marker" | head -1)"
    marker_boot="$(sed -n 's/^boot_id=//p' "$marker" | head -1)"
    if [[ "$marker_boot" == "$current_boot" && "$marker_pid" =~ ^[0-9]+$ ]] && \
       kill -0 "$marker_pid" 2>/dev/null; then
      shopt -u nullglob
      return 0
    fi
    rm -f "$marker"
  done
  shopt -u nullglob
  return 1
}

acquire_docker_lock() {
  while true; do
    while baseline_priority_active; do
      write_status yielding_to_baseline "${official_count:-0}" "${prebuilt_count:-0}" \
        "${pending_count:-0}" "${archive_count:-0}" "baseline worker is waiting for Docker"
      sleep "$DOCKER_PRIORITY_POLL_SECONDS"
    done
    flock -x 8
    if ! baseline_priority_active; then
      return 0
    fi
    flock -u 8
    sleep "$DOCKER_PRIORITY_POLL_SECONDS"
  done
}

cleanup() {
  write_status stopped "${official_count:-0}" "${prebuilt_count:-0}" "${pending_count:-0}" "${archive_count:-0}" "supervisor exited"
  rm -f "$PID_FILE"
}

request_stop() {
  log "Stop requested; exiting after the active child command returns"
  exit 0
}

trap cleanup EXIT
trap request_stop TERM INT

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  log "Another rolling prebuild supervisor owns $LOCK_FILE"
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"
exec 8>"$DOCKER_OPERATION_LOCK"

if [[ ! -s "$MANIFEST" || ! -s "$DEPS_ARCHIVE" ]]; then
  log "Missing manifest or dependency archive"
  exit 1
fi

total="$(( $(wc -l < "$MANIFEST") - 1 ))"
if (( total != 300 )); then
  log "Manifest must contain exactly 300 instances; found $total"
  exit 1
fi

inventory="$IMAGE_DIR/.rolling_prebuild/docker-images.txt"
pending_all="$IMAGE_DIR/.rolling_prebuild/pending-all.txt"
selected="$IMAGE_DIR/.rolling_prebuild/selected-batch.txt"
prebuilt_loaded="$IMAGE_DIR/.rolling_prebuild/prebuilt-loaded.txt"
durable_list="$IMAGE_DIR/.rolling_prebuild/durable-instances.txt"

refresh_durable_list() {
  "$PERSIST_SCRIPT" list > "$durable_list"
  durable_count="$(wc -l < "$durable_list" | tr -d ' ')"
}

scan_inventory() {
  docker image ls --format '{{.Repository}}:{{.Tag}}' > "$inventory"
  : > "$pending_all"
  : > "$prebuilt_loaded"
  official_count=0
  prebuilt_count=0
  while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
    [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
    if grep -Fxq "$remote_image" "$inventory" || grep -Fxq "$local_image" "$inventory"; then
      official_count=$((official_count + 1))
      # build_images derives final tags from the official image name
      # (repo_1776_repo), not from our convenience alias (repo__repo).
      custom_tag="${remote_image##*/}"
      custom_tag="${custom_tag%%:*}"
      agent_image="ghcr.io/openhands/eval-agent-server:${EXPECTED_PREFIX}-${custom_tag}-source-minimal"
      if grep -Fxq "$agent_image" "$inventory"; then
        prebuilt_count=$((prebuilt_count + 1))
        printf '%s\n' "$instance_id" >> "$prebuilt_loaded"
      else
        printf '%s\n' "$instance_id" >> "$pending_all"
      fi
    fi
  done < "$MANIFEST"
  pending_count="$(wc -l < "$pending_all" | tr -d ' ')"
  archive_count="$(find "$IMAGE_DIR" -maxdepth 1 -type f -name '*.tar.gz' | wc -l | tr -d ' ')"
  durable_count="$("$PERSIST_SCRIPT" count)"
}

dependencies_ready() {
  grep -Fxq 'python:3.12-bullseye' "$inventory" &&
    grep -Fxq 'ghcr.io/astral-sh/uv:latest' "$inventory" &&
    grep -Fxq 'docker/dockerfile:1.7' "$inventory"
}

restore_builder_archive() {
  if docker image inspect "$BUILDER_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  if [[ ! -s "$BUILDER_ARCHIVE" ]]; then
    return 0
  fi
  log "Restoring cached shared builder from $BUILDER_ARCHIVE"
  docker load -i "$BUILDER_ARCHIVE" >> "$LOG" 2>&1
}

save_builder_archive() {
  if [[ -s "$BUILDER_ARCHIVE" ]] || ! docker image inspect "$BUILDER_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  local part="$BUILDER_ARCHIVE.part.$$"
  log "Saving shared builder cache to $BUILDER_ARCHIVE"
  if docker save "$BUILDER_IMAGE" | gzip -1 > "$part"; then
    mv -f "$part" "$BUILDER_ARCHIVE"
    log "Shared builder cache saved"
  else
    rm -f "$part"
    log "Shared builder cache save failed; the in-daemon image remains usable"
    return 1
  fi
}

log "Rolling supervisor started total=$total batch_size=$BATCH_SIZE docker_host=$DOCKER_HOST prefix=$EXPECTED_PREFIX"
official_count=0
prebuilt_count=0
pending_count=0
archive_count=0
durable_count=0

while true; do
  if ! docker info >/dev/null 2>&1; then
    write_status docker_unavailable "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "waiting for DinD"
    log "Docker unavailable; waiting without touching archives"
    sleep "$IDLE_SECONDS"
    continue
  fi

  refresh_durable_list

  if (( PRUNE_DURABLE_LOADED == 1 && durable_count > 0 )); then
    write_status pruning "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "removing durable images from bounded DinD cache"
    acquire_docker_lock
    "$PERSIST_SCRIPT" prune "$durable_list" 0 >> "$LOG" 2>&1 || true
    flock -u 8
  fi

  if (( RESTORE_DURABLE == 1 )); then
    write_status restoring "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "restoring durable agent images"
    restore_rc=0
    acquire_docker_lock
    "$PERSIST_SCRIPT" restore "" "$BATCH_SIZE" >> "$LOG" 2>&1 || restore_rc=$?
    flock -u 8
    if (( restore_rc != 0 )); then
      log "Durable agent-image restore pass rc=$restore_rc; will retry"
      sleep "$IDLE_SECONDS"
      continue
    fi
  fi

  write_status loading "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "loading at most $BATCH_SIZE archives"
  log "Starting serialized official-image load pass"
  load_rc=0
  acquire_docker_lock
  env SKIP_INSTANCES_FILE="$durable_list" MAX_LOADS_PER_PASS="$BATCH_SIZE" EXIT_AFTER_PASS=1 POLL_SECONDS="$IDLE_SECONDS" \
    "$PRELOAD_SCRIPT" >> "$LOG" 2>&1 || load_rc=$?
  flock -u 8
  if (( load_rc != 0 )); then
    log "Official-image load pass rc=$load_rc; will retry"
    sleep "$IDLE_SECONDS"
    continue
  fi

  acquire_docker_lock
  scan_inventory
  scan_rc=$?
  flock -u 8
  if (( scan_rc != 0 )); then
    log "Docker inventory failed after load pass; will retry"
    sleep "$IDLE_SECONDS"
    continue
  fi
  write_status inventory "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "serialized scan complete"
  log "Inventory official=$official_count/300 prebuilt=$prebuilt_count/300 pending_loaded=$pending_count archives=$archive_count/300"

  persist_rc=0
  "$PERSIST_SCRIPT" archive-loaded "$prebuilt_loaded" 0 >> "$LOG" 2>&1 || persist_rc=$?
  durable_count="$("$PERSIST_SCRIPT" count)"
  if (( persist_rc != 0 )); then
    write_status archive_failed "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "failed to persist loaded agent image"
    log "Durable agent-image archive pass rc=$persist_rc; refusing to advance"
    sleep "$IDLE_SECONDS"
    continue
  fi
  log "Durable agent images=$durable_count/300"

  if (( archive_count == total && durable_count == total )); then
    write_status complete "$official_count" "$prebuilt_count" 0 "$archive_count" "all archives verified and all agent images durable"
    log "COMPLETE all 300 official archives and all 300 durable agent images are ready"
    trap - EXIT TERM INT
    rm -f "$PID_FILE"
    exit 0
  fi

  if (( pending_count > 0 )); then
    if ! dependencies_ready; then
      write_status dependency_load "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "loading pinned amd64 dependencies"
      log "Loading pinned prebuild dependencies"
      dependency_rc=0
      acquire_docker_lock
      docker load -i "$DEPS_ARCHIVE" >> "$LOG" 2>&1 || dependency_rc=$?
      flock -u 8
      if (( dependency_rc != 0 )); then
        log "Dependency load failed; will retry"
        sleep "$IDLE_SECONDS"
        continue
      fi
    fi

    restore_rc=0
    acquire_docker_lock
    restore_builder_archive || restore_rc=$?
    flock -u 8
    if (( restore_rc != 0 )); then
      log "Shared builder restore failed; build will recreate it"
    fi

    head -n "$BATCH_SIZE" "$pending_all" > "$selected"
    selected_count="$(wc -l < "$selected" | tr -d ' ')"
    write_status prebuilding "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "selected=$selected_count"
    log "Starting serialized agent-image prebuild selected=$selected_count"
    build_rc=0
    env SELECT_FILE="$selected" LOG_ROOT="$LOG_ROOT/builder" PREBUILD_WORKERS="$PREBUILD_WORKERS" IMAGE_TAG_PREFIX="$EXPECTED_PREFIX" \
      "$PREBUILD_SCRIPT" >> "$LOG" 2>&1 || build_rc=$?
    log "Agent-image prebuild command finished rc=$build_rc"

    persist_rc=0
    verify_rc=0
    "$PERSIST_SCRIPT" archive-loaded "$selected" 0 >> "$LOG" 2>&1 || persist_rc=$?
    "$PERSIST_SCRIPT" verify "$selected" 0 >> "$LOG" 2>&1 || verify_rc=$?
    save_builder_archive || true
    if (( persist_rc == 0 && verify_rc == 0 )); then
      if (( PRUNE_SELECTED_AFTER_ARCHIVE == 1 )); then
        acquire_docker_lock
        "$PERSIST_SCRIPT" prune "$selected" 0 >> "$LOG" 2>&1 || true
        if (( PRUNE_BUILD_CACHE == 1 )); then
          docker builder prune -af >> "$LOG" 2>&1 || true
        fi
        flock -u 8
      fi
    fi
    acquire_docker_lock
    scan_inventory
    scan_rc=$?
    flock -u 8
    if (( persist_rc != 0 || verify_rc != 0 )); then
      log "Selected agent-image archive verification failed archive_rc=$persist_rc verify_rc=$verify_rc"
      build_rc=1
    fi

    if (( scan_rc == 0 )); then
      write_status batch_finished "$official_count" "$prebuilt_count" "$pending_count" "$archive_count" "build_rc=$build_rc selected=$selected_count"
      log "Post-build inventory official=$official_count/300 prebuilt=$prebuilt_count/300 pending_loaded=$pending_count"
    fi
    if (( build_rc != 0 )); then
      sleep "$IDLE_SECONDS"
    fi
    continue
  fi

  write_status waiting_for_archives "$official_count" "$prebuilt_count" 0 "$archive_count" "no loaded image awaits prebuild"
  log "No loaded image awaits prebuild; waiting for additional uploaded archives"
  sleep "$IDLE_SECONDS"
done
