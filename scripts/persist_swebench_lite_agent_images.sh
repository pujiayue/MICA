#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/MICA/code_ready}"
MANIFEST="${MANIFEST:-$ROOT/data/swebench_lite_image_manifest.tsv}"
IMAGE_DIR="${IMAGE_DIR:-/root/data/swebench_lite_official_images}"
OCI_DIR="${AGENT_OCI_DIR:-$IMAGE_DIR/.agent_prebuild_oci}"
RECORD_DIR="$OCI_DIR/records"
TMP_DIR="$OCI_DIR/tmp"
RESTORE_TMP_DIR="${AGENT_RESTORE_TMP_DIR:-/dev/shm/mica-agent-restore}"
SDK_DOCKERFILE="$ROOT/integrations/openhands-benchmarks/vendor/software-agent-sdk/openhands-agent-server/openhands/agent_server/docker/Dockerfile"
if [[ -s "$SDK_DOCKERFILE" ]]; then
  DOCKERFILE_HASH="$(sha256sum "$SDK_DOCKERFILE" | awk '{print substr($1, 1, 7)}')"
else
  DOCKERFILE_HASH="9e7aeb6"
fi
EXPECTED_PREFIX="${IMAGE_TAG_PREFIX:-unknown-$DOCKERFILE_HASH}"
ACTION="${1:-}"
SELECT_FILE="${2:-}"
LIMIT="${3:-0}"
DIRECT_DOCKER_RESTORE="${DIRECT_DOCKER_RESTORE:-0}"
RESTORE_MANAGE_LOCKS="${RESTORE_MANAGE_LOCKS:-0}"
# Docker imports are already serialized by RESTORE_OPERATION_LOCK.  The
# optional runtime lock is a stricter compatibility mode that also waits for
# every active BuildKit session to finish.  It is disabled by default after a
# live canary verified that this DinD daemon can safely import an image while
# an agent session continues to make progress.
RESTORE_BLOCK_ACTIVE_RUNTIME="${RESTORE_BLOCK_ACTIVE_RUNTIME:-0}"
RESTORE_RUNTIME_LOCK="${RESTORE_RUNTIME_LOCK:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock}"
RESTORE_OPERATION_LOCK="${RESTORE_OPERATION_LOCK:-/root/data/mica_experiments/swebench_lite_prebuild/docker-operation.lock}"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  DOCKER_HOST="$(tr '\0' '\n' </proc/1/environ | sed -n 's/^DOCKER_HOST=//p' | head -1)"
fi
if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && DOCKER_HOST="unix://$docker_socket"
fi
DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
export DOCKER_HOST DOCKER_API_VERSION

log() {
  printf '[%s] AGENT_OCI %s\n' "$(date -Is)" "$*"
}

if [[ ! -s "$MANIFEST" ]]; then
  log "manifest missing: $MANIFEST"
  exit 1
fi
if ! command -v skopeo >/dev/null 2>&1; then
  log "skopeo is required"
  exit 1
fi
mkdir -p "$OCI_DIR" "$RECORD_DIR" "$TMP_DIR" "$RESTORE_TMP_DIR"

purge_stale_restore_scratch() {
  local file name pid now mtime
  now="$(date +%s)"
  for file in "$RESTORE_TMP_DIR"/restore.*.tar; do
    [[ -f "$file" ]] || continue
    name="${file##*/}"
    pid="${name#restore.}"
    pid="${pid%.tar}"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    mtime="$(stat -c %Y "$file" 2>/dev/null || printf '%s' "$now")"
    if (( now - mtime >= 600 )) && ! kill -0 "$pid" 2>/dev/null; then
      rm -f -- "$file"
      log "RESTORE_SCRATCH_PRUNED file=$file dead_pid=$pid"
    fi
  done
}

purge_stale_restore_scratch

selected() {
  local instance_id="$1"
  [[ -z "$SELECT_FILE" ]] || grep -Fxq "$instance_id" "$SELECT_FILE"
}

agent_image_for() {
  local remote_image="$1" custom_tag
  custom_tag="${remote_image##*/}"
  custom_tag="${custom_tag%%:*}"
  printf 'ghcr.io/openhands/eval-agent-server:%s-%s-source-minimal\n' \
    "$EXPECTED_PREFIX" "$custom_tag"
}

oci_tag_for() {
  local instance_id="$1"
  printf 'case-%s\n' "$(printf '%s' "$instance_id" | sha256sum | awk '{print substr($1, 1, 24)}')"
}

record_valid() {
  local instance_id="$1" record="$RECORD_DIR/$instance_id.digest" expected actual oci_tag
  [[ -s "$record" && -s "$OCI_DIR/index.json" ]] || return 1
  expected="$(awk 'NR==1 {print $1}' "$record")"
  [[ -n "$expected" ]] || return 1
  oci_tag="$(oci_tag_for "$instance_id")"
  actual="$(skopeo inspect --format '{{.Digest}}' "oci:$OCI_DIR:$oci_tag" 2>/dev/null)" || return 1
  [[ "$actual" == "$expected" ]]
}

backup_index() {
  local tmp="$OCI_DIR/index.json.backup.tmp.$$"
  cp "$OCI_DIR/index.json" "$tmp" && mv -f "$tmp" "$OCI_DIR/index.json.backup"
}

archive_one() {
  local instance_id="$1" remote_image="$2" agent_image digest record tmp oci_tag docker_archive
  agent_image="$(agent_image_for "$remote_image")"
  oci_tag="$(oci_tag_for "$instance_id")"
  record="$RECORD_DIR/$instance_id.digest"
  if [[ -s "$record" ]]; then
    if record_valid "$instance_id"; then
      return 2
    fi
    log "ARCHIVE_RECORD_INVALID instance=$instance_id"
    return 1
  fi
  if ! docker image inspect "$agent_image" >/dev/null 2>&1; then
    return 2
  fi
  docker_archive="$TMP_DIR/archive.$$.tar"
  log "ARCHIVE_START instance=$instance_id image=$agent_image"
  if ! docker save -o "$docker_archive" "$agent_image"; then
    rm -f "$docker_archive"
    log "ARCHIVE_DOCKER_SAVE_FAIL instance=$instance_id"
    return 1
  fi
  if ! skopeo copy "docker-archive:$docker_archive" "oci:$OCI_DIR:$oci_tag"; then
    rm -f "$docker_archive"
    log "ARCHIVE_FAIL instance=$instance_id"
    return 1
  fi
  rm -f "$docker_archive"
  digest="$(skopeo inspect --format '{{.Digest}}' "oci:$OCI_DIR:$oci_tag" 2>/dev/null)" || {
    log "ARCHIVE_VERIFY_FAIL instance=$instance_id"
    return 1
  }
  tmp="$record.tmp.$$"
  printf '%s  %s\n' "$digest" "$agent_image" > "$tmp"
  mv -f "$tmp" "$record"
  backup_index || {
    log "INDEX_BACKUP_FAIL instance=$instance_id"
    return 1
  }
  log "ARCHIVED instance=$instance_id digest=$digest"
}

prune_one() {
  local instance_id="$1" remote_image="$2" local_image="$3"
  local agent_image custom_tag base_image
  agent_image="$(agent_image_for "$remote_image")"
  custom_tag="${remote_image##*/}"
  custom_tag="${custom_tag%%:*}"
  base_image="ghcr.io/openhands/eval-base:${DOCKERFILE_HASH}-${custom_tag}"
  if ! docker image inspect "$agent_image" >/dev/null 2>&1 &&
     ! docker image inspect "$base_image" >/dev/null 2>&1 &&
     ! docker image inspect "$remote_image" >/dev/null 2>&1 &&
     ! docker image inspect "$local_image" >/dev/null 2>&1; then
    return 2
  fi
  record_valid "$instance_id" || {
    log "PRUNE_REFUSED_INVALID_RECORD instance=$instance_id"
    return 1
  }
  docker image rm -f "$agent_image" "$base_image" "$remote_image" "$local_image" >/dev/null 2>&1 || true
  log "PRUNED instance=$instance_id"
}

restore_one() {
  local instance_id="$1" remote_image="$2" agent_image record oci_tag docker_archive
  local direct_rc=1 locks_held=0 runtime_lock_held=0
  agent_image="$(agent_image_for "$remote_image")"
  oci_tag="$(oci_tag_for "$instance_id")"
  record="$RECORD_DIR/$instance_id.digest"
  [[ -s "$record" ]] || return 2
  if docker image inspect "$agent_image" >/dev/null 2>&1; then
    return 2
  fi
  record_valid "$instance_id" || return 2
  # This tar is only a transport scratch file; durable OCI data stays under
  # OCI_DIR. Keep scratch on local tmpfs so a restore does not write and then
  # reread several GiB through the shared Lustre filesystem.
  docker_archive="$RESTORE_TMP_DIR/restore.$$.tar"
  log "RESTORE_START instance=$instance_id image=$agent_image"
  # Stream OCI blobs straight into the DinD daemon. This avoids materializing
  # and rereading a multi-gigabyte docker-archive tar for every benchmark case.
  # Keep the proven archive path as an automatic compatibility fallback.
  if [[ "$DIRECT_DOCKER_RESTORE" == 1 && "$RESTORE_MANAGE_LOCKS" != 1 ]]; then
    if skopeo copy --dest-daemon-host "$DOCKER_HOST" \
      "oci:$OCI_DIR:$oci_tag" "docker-daemon:$agent_image"; then
      direct_rc=0
      log "RESTORE_DIRECT_OK instance=$instance_id"
    else
      log "RESTORE_DIRECT_FALLBACK instance=$instance_id"
    fi
  fi
  if (( direct_rc == 0 )); then
    if docker image inspect "$agent_image" >/dev/null 2>&1; then
      log "RESTORED instance=$instance_id"
      return 0
    fi
    log "RESTORE_DIRECT_VERIFY_FAIL instance=$instance_id"
  fi
  if ! skopeo copy "oci:$OCI_DIR:$oci_tag" "docker-archive:$docker_archive:$agent_image"; then
    rm -f "$docker_archive"
    log "RESTORE_FAIL instance=$instance_id"
    return 1
  fi
  # Durable workers can prepare their tar streams concurrently while existing
  # BuildKit sessions are still running. Docker imports remain mutually
  # exclusive, but need not wait for an unrelated live agent session unless
  # strict runtime blocking is explicitly requested.
  if [[ "$RESTORE_MANAGE_LOCKS" == 1 ]]; then
    if [[ "$RESTORE_BLOCK_ACTIVE_RUNTIME" == 1 ]]; then
      exec 7>"$RESTORE_RUNTIME_LOCK"
      flock -x 7
      runtime_lock_held=1
    fi
  fi
  # The caller may already hold the runtime lock, so do not reacquire it in
  # that mode. Docker imports still need their own independent operation lock:
  # validation and workspace creation can request the same OCI image at once.
  exec 8>"$RESTORE_OPERATION_LOCK"
  flock -x 8
  locks_held=1
  # Another lane may have loaded the same image while this lane prepared its
  # archive. Avoid a redundant multi-gigabyte daemon import.
  if docker image inspect "$agent_image" >/dev/null 2>&1; then
    rm -f "$docker_archive"
    if (( locks_held == 1 )); then
      flock -u 8
      exec 8>&-
      if (( runtime_lock_held == 1 )); then
        flock -u 7
        exec 7>&-
      fi
    fi
    log "RESTORE_ALREADY_LOADED_AFTER_PREPARE instance=$instance_id"
    return 2
  fi
  if ! docker load -i "$docker_archive"; then
    rm -f "$docker_archive"
    if (( locks_held == 1 )); then
      flock -u 8
      exec 8>&-
      if (( runtime_lock_held == 1 )); then
        flock -u 7
        exec 7>&-
      fi
    fi
    log "RESTORE_DOCKER_LOAD_FAIL instance=$instance_id"
    return 1
  fi
  rm -f "$docker_archive"
  if (( locks_held == 1 )); then
    flock -u 8
    exec 8>&-
    if (( runtime_lock_held == 1 )); then
      flock -u 7
      exec 7>&-
    fi
  fi
  if ! docker image inspect "$agent_image" >/dev/null 2>&1; then
    log "RESTORE_VERIFY_FAIL instance=$instance_id"
    return 1
  fi
  log "RESTORED instance=$instance_id"
}

case "$ACTION" in
  archive-loaded)
    archived=0
    failed=0
    while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
      [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
      selected "$instance_id" || continue
      rc=0
      archive_one "$instance_id" "$remote_image" || rc=$?
      if (( rc == 0 )); then
        archived=$((archived + 1))
      elif (( rc == 1 )); then
        failed=$((failed + 1))
      fi
      if (( LIMIT > 0 && archived >= LIMIT )); then
        break
      fi
    done < "$MANIFEST"
    log "ARCHIVE_PASS archived=$archived failed=$failed durable=$(find "$RECORD_DIR" -maxdepth 1 -type f -name '*.digest' | wc -l)"
    (( failed == 0 ))
    ;;
  restore)
    restored=0
    failed=0
    while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
      [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
      selected "$instance_id" || continue
      rc=0
      restore_one "$instance_id" "$remote_image" || rc=$?
      if (( rc == 0 )); then
        restored=$((restored + 1))
      elif (( rc == 1 )); then
        failed=$((failed + 1))
      fi
      if (( LIMIT > 0 && restored >= LIMIT )); then
        break
      fi
    done < "$MANIFEST"
    log "RESTORE_PASS restored=$restored failed=$failed durable=$(find "$RECORD_DIR" -maxdepth 1 -type f -name '*.digest' | wc -l)"
    (( failed == 0 ))
    ;;
  count)
    find "$RECORD_DIR" -maxdepth 1 -type f -name '*.digest' | wc -l | tr -d ' '
    ;;
  list)
    find "$RECORD_DIR" -maxdepth 1 -type f -name '*.digest' -printf '%f\n' \
      | sed 's/\.digest$//' | sort
    ;;
  verify)
    verified=0
    failed=0
    while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
      [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
      selected "$instance_id" || continue
      if record_valid "$instance_id"; then
        verified=$((verified + 1))
      else
        failed=$((failed + 1))
        log "VERIFY_FAIL instance=$instance_id"
      fi
    done < "$MANIFEST"
    log "VERIFY_PASS verified=$verified failed=$failed"
    (( failed == 0 && verified > 0 ))
    ;;
  prune)
    pruned=0
    failed=0
    while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
      [[ "$instance_id" == "instance_id" || -z "$instance_id" ]] && continue
      selected "$instance_id" || continue
      rc=0
      prune_one "$instance_id" "$remote_image" "$local_image" || rc=$?
      if (( rc == 0 )); then
        pruned=$((pruned + 1))
      elif (( rc == 1 )); then
        failed=$((failed + 1))
      fi
      if (( LIMIT > 0 && pruned >= LIMIT )); then
        break
      fi
    done < "$MANIFEST"
    log "PRUNE_PASS pruned=$pruned failed=$failed"
    (( failed == 0 ))
    ;;
  *)
    echo "usage: $0 {archive-loaded|restore|count|list|verify|prune} [select-file] [limit]" >&2
    exit 2
    ;;
esac
