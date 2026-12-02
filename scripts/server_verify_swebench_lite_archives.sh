#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/MICA/code_ready}"
MANIFEST="${MANIFEST:-$ROOT/data/swebench_lite_image_manifest.tsv}"
IMAGE_DIR="${IMAGE_DIR:-/root/data/swebench_lite_official_images}"
POLL_SECONDS="${POLL_SECONDS:-30}"
STATUS_FILE="${STATUS_FILE:-$IMAGE_DIR/archive_verify.status}"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S%z')" "$*"
}

while true; do
  total=0
  present=0
  verified=0
  failed=0

  while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
    [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
    total=$((total + 1))
    archive="$IMAGE_DIR/$tar_name"
    checksum="$archive.sha256"
    marker="$archive.server_verified.sha256"
    [[ -s "$archive" ]] || continue
    present=$((present + 1))

    expected=""
    [[ -s "$checksum" ]] && expected="$(awk 'NR==1 {print $1}' "$checksum")"
    if [[ -n "$expected" && -s "$marker" && "$(awk 'NR==1 {print $1}' "$marker")" == "$expected" ]]; then
      verified=$((verified + 1))
      continue
    fi

    log "VERIFY [$present/$total] $instance_id"
    actual="$(sha256sum "$archive" | awk '{print $1}')"
    if [[ -n "$expected" && "$actual" != "$expected" ]]; then
      failed=$((failed + 1))
      log "CHECKSUM_FAIL $instance_id expected=$expected actual=$actual"
      continue
    fi
    if [[ -z "$expected" ]]; then
      printf '%s  %s\n' "$actual" "$archive" > "$checksum"
    fi
    printf '%s  %s\n' "$actual" "$archive" > "$marker"
    verified=$((verified + 1))
  done < "$MANIFEST"

  printf 'updated_at=%s\ntotal=%s\npresent=%s\nverified=%s\nfailed=%s\n' \
    "$(date -Is)" "$total" "$present" "$verified" "$failed" > "$STATUS_FILE"
  log "PASS total=$total present=$present verified=$verified failed=$failed"
  if (( verified >= total )); then
    exit 0
  fi
  sleep "$POLL_SECONDS"
done
