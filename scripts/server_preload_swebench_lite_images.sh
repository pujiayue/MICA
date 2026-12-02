#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/MICA/code_ready}"
MANIFEST="${MANIFEST:-$ROOT/data/swebench_lite_image_manifest.tsv}"
IMAGE_DIR="${IMAGE_DIR:-/root/data/swebench_lite_official_images}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
MAX_LOADS_PER_PASS="${MAX_LOADS_PER_PASS:-0}"
EXIT_AFTER_PASS="${EXIT_AFTER_PASS:-0}"
SKIP_INSTANCES_FILE="${SKIP_INSTANCES_FILE:-}"
STATUS_FILE="${STATUS_FILE:-$IMAGE_DIR/preload.status}"
RECOVERED_DIR="${RECOVERED_DIR:-$IMAGE_DIR/.recovered}"
if [[ -z "${DOCKER_HOST:-}" ]]; then
  DOCKER_HOST="$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^DOCKER_HOST=//p' | head -1)"
fi
if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && DOCKER_HOST="unix://$docker_socket"
fi
DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
export DOCKER_HOST DOCKER_API_VERSION

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S%z')" "$*"; }
free_gib() { df -BG "$IMAGE_DIR" | awk 'NR==2 {gsub(/G/, "", $4); print $4}'; }
image_exists() { docker image inspect "$1" >/dev/null 2>&1; }
skip_instance() {
  [[ -n "$SKIP_INSTANCES_FILE" && -s "$SKIP_INSTANCES_FILE" ]] && grep -Fxq "$1" "$SKIP_INSTANCES_FILE"
}

if [[ ! -f "$MANIFEST" || ! -d "$IMAGE_DIR" ]]; then
  log "Missing manifest or image directory"
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  log "Docker unavailable at $DOCKER_HOST"
  exit 1
fi
mkdir -p "$RECOVERED_DIR"

while true; do
  available=0
  loaded=0
  loaded_this_pass=0
  skipped_durable=0
  failed=0
  total=0

  while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
    [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
    total=$((total + 1))
    if skip_instance "$instance_id"; then
      skipped_durable=$((skipped_durable + 1))
      continue
    fi
    archive="$IMAGE_DIR/$tar_name"
    checksum="$archive.sha256"
    valid_marker="$archive.docker_archive_valid"

    if image_exists "$remote_image" || image_exists "$local_image"; then
      image_exists "$remote_image" || docker tag "$local_image" "$remote_image"
      image_exists "$local_image" || docker tag "$remote_image" "$local_image"
      loaded=$((loaded + 1))
      continue
    fi
    [[ -s "$archive" ]] || continue
    available=$((available + 1))
    if (( $(free_gib) < MIN_FREE_GIB )); then
      log "Only $(free_gib) GiB free; pausing preload before $instance_id"
      break
    fi

    expected=""
    [[ -s "$checksum" ]] && expected="$(awk 'NR==1 {print $1}' "$checksum")"
    marker="$archive.server_verified.sha256"
    if [[ -n "$expected" && -s "$marker" && "$(awk 'NR==1 {print $1}' "$marker")" == "$expected" ]]; then
      actual="$expected"
    else
      actual="$(sha256sum "$archive" | awk '{print $1}')"
      if [[ -n "$expected" && "$expected" != "$actual" ]]; then
        log "CHECKSUM_FAIL $instance_id $tar_name"
        failed=$((failed + 1))
        continue
      fi
      [[ -n "$expected" ]] || printf '%s  %s\n' "$actual" "$archive" > "$checksum"
    fi

    load_path="$archive"
    if [[ ! -s "$valid_marker" ]]; then
      recovered_path="$RECOVERED_DIR/$tar_name"
      load_path="$recovered_path"
      if [[ ! -s "$recovered_path" ]]; then
        log "RECOVER $instance_id from polluted skopeo archive"
        tmp="$recovered_path.part"
        rm -f "$tmp"
        if ! "$ROOT/scripts/recover_skopeo_polluted_docker_archive.py" "$archive" --output "$tmp"; then
          log "RECOVER_FAIL $instance_id"
          failed=$((failed + 1))
          continue
        fi
        if ! gzip -t "$tmp"; then
          log "RECOVER_GZIP_FAIL $instance_id"
          failed=$((failed + 1))
          continue
        fi
        mv "$tmp" "$recovered_path"
      fi
    fi

    log "LOAD $instance_id from $(basename "$load_path")"
    if docker load -i "$load_path"; then
      if image_exists "$remote_image"; then
        docker tag "$remote_image" "$local_image"
      elif image_exists "$local_image"; then
        docker tag "$local_image" "$remote_image"
      else
        log "TAG_FAIL $instance_id after docker load"
        failed=$((failed + 1))
        continue
      fi
      loaded=$((loaded + 1))
      loaded_this_pass=$((loaded_this_pass + 1))
      log "READY $instance_id"
      if (( MAX_LOADS_PER_PASS > 0 && loaded_this_pass >= MAX_LOADS_PER_PASS )); then
        log "BATCH_LIMIT reached loaded_this_pass=$loaded_this_pass"
        break
      fi
    else
      log "LOAD_FAIL $instance_id"
      failed=$((failed + 1))
    fi
  done < "$MANIFEST"

  printf 'updated_at=%s\ntotal=%s\narchives_available=%s\nimages_loaded_scanned=%s\nloaded_this_pass=%s\nskipped_durable=%s\nfailed_this_pass=%s\nfree_gib=%s\n' \
    "$(date -Is)" "$total" "$available" "$loaded" "$loaded_this_pass" "$skipped_durable" "$failed" "$(free_gib)" > "$STATUS_FILE"
  log "PASS total=$total available=$available loaded_scanned=$loaded loaded_this_pass=$loaded_this_pass skipped_durable=$skipped_durable failed=$failed free_gib=$(free_gib)"
  if (( loaded + skipped_durable >= total )); then
    log "All $total SWE-bench Lite images are loaded or durably prebuilt"
    exit 0
  fi
  if (( EXIT_AFTER_PASS == 1 )); then
    log "EXIT_AFTER_PASS requested"
    exit 0
  fi
  sleep "$POLL_SECONDS"
done
