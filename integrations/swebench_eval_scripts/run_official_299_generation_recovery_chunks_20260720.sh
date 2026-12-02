#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
SELECT_ALL="$ROOT/openhands_swebench_lite/config/swebench_lite_test_299_generation_recovery_235_20260720.txt"
MANIFEST="$ROOT/mica_project/data/swebench_lite_image_manifest.tsv"
ORIG_RUN="$ROOT/openhands_swebench_lite/runs/official_qwen36_baseline_299/princeton-nlp__SWE-bench_Lite-test/openai/Qwen3.6-35B-A3B_sdk_43376f1_maxiter_300_N_qwen36_baseline_pre_ca_rewind_299_retry_until_evaluable_max300_20260718_134749/output.jsonl"
FULL_RECOVERY_DIR="$ROOT/openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery"
OUT_DIR="$ROOT/openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery_chunks"
CHUNK_DIR="$OUT_DIR/chunks"
LOG_DIR="$OUT_DIR/logs"
STATE="$OUT_DIR/recovery_state.tsv"
MAXITER_STATE="$OUT_DIR/maxiter_requeue_state.tsv"
LOCK_DIR="${LOCK_DIR:-$OUT_DIR/locks}"
WORKER_ID="${WORKER_ID:-worker_$(hostname)_$$}"
LLM_CONFIG="${LLM_CONFIG:-.llm_config/qwen36_local_mica_docker.json}"
CHUNK_SIZE="${CHUNK_SIZE:-5}"
SLEEP_AFTER_EMPTY="${SLEEP_AFTER_EMPTY:-300}"
MAX_ITERATIONS_BASE="${MAX_ITERATIONS_BASE:-500}"
MAX_ITERATIONS_STEP=0
MAX_ITERATIONS_CAP=500
MAXITER_ATTEMPTS_BEFORE_TAIL=1
CONVERSATION_TIMEOUT="${CONVERSATION_TIMEOUT:-10800}"

mkdir -p "$CHUNK_DIR" "$LOG_DIR" "$LOCK_DIR"

export DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016"
export NO_PROXY=localhost,127.0.0.1
export OPENHANDS_SUPPRESS_BANNER=1
export CONVERSATION_TIMEOUT
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

log() {
  printf '[%s] [%s] %s\n' "$(date -Is)" "$WORKER_ID" "$*" | tee -a "$LOG_DIR/recovery_chunks.log"
}

lock_path_for() {
  local instance_id="$1"
  printf '%s/%s.lock' "$LOCK_DIR" "${instance_id//[^A-Za-z0-9_.-]/_}"
}

acquire_case_lock() {
  local instance_id="$1"
  local lock_path
  lock_path="$(lock_path_for "$instance_id")"
  if mkdir "$lock_path" 2>/dev/null; then
    {
      echo "worker_id=$WORKER_ID"
      echo "pid=$$"
      echo "instance_id=$instance_id"
      echo "created_at=$(date -Is)"
    } > "$lock_path/meta.txt"
    return 0
  fi
  log "case_lock_busy instance=$instance_id lock=$lock_path"
  return 1
}

release_case_lock() {
  local instance_id="$1"
  local lock_path
  lock_path="$(lock_path_for "$instance_id")"
  if [[ -f "$lock_path/meta.txt" ]] && grep -qx "worker_id=$WORKER_ID" "$lock_path/meta.txt"; then
    rm -rf "$lock_path"
  fi
}

queue_python() {
  PYTHONPATH="$BENCH${PYTHONPATH:+:$PYTHONPATH}" "$BENCH/.venv/bin/python" - "$ROOT" "$SELECT_ALL" "$MANIFEST" "$ORIG_RUN" "$FULL_RECOVERY_DIR" "$OUT_DIR" "$MAXITER_STATE" "$CHUNK_SIZE" "$MAX_ITERATIONS_BASE" "$MAX_ITERATIONS_STEP" "$MAXITER_ATTEMPTS_BEFORE_TAIL" "$@"
}

write_chunk() {
  local chunk_select="$1"
  local chunk_images="$2"
  local chunk_meta="${chunk_select}.queue_meta.tsv"
  queue_python write_chunk "$chunk_select" "$chunk_images" "$chunk_meta" <<'PY'
import csv
import json
import sys
from pathlib import Path
from benchmarks.swebench import constants
from benchmarks.utils.patch_utils import remove_files_from_patch

(
    root,
    select_all,
    manifest,
    orig_run,
    full_recovery_dir,
    out_dir,
    state_path,
    chunk_size,
    max_base,
    max_step,
    attempts_before_tail,
    command,
    chunk_select,
    chunk_images,
    chunk_meta,
) = sys.argv[1:]
chunk_size = int(chunk_size)
max_base = int(max_base)
max_step = int(max_step)
attempts_before_tail = int(attempts_before_tail)

def read_ids(path):
    p = Path(path)
    return [x.strip() for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

def completed_from_jsonl(path):
    p = Path(path)
    done = set()
    if not p.exists():
        return done
    with p.open(errors="ignore") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            iid = row.get("instance_id") or row.get("id")
            test_result = row.get("test_result")
            patch = test_result.get("git_patch", "") if isinstance(test_result, dict) else ""
            if not patch:
                for key in ("model_patch", "git_patch", "patch", "diff"):
                    if isinstance(row.get(key), str) and row[key].strip():
                        patch = row[key]
                        break
            production_patch = remove_files_from_patch(patch, constants.SETUP_FILES_TO_REMOVE)
            if iid and production_patch.strip():
                done.add(str(iid))
    return done

def maxiter_seed_from_errors(path):
    p = Path(path)
    found = {}
    if not p.exists():
        return found
    with p.open(errors="ignore") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if "MaxIterationsReached" not in str(row.get("error") or ""):
                continue
            iid = row.get("instance_id") or row.get("id")
            if not iid:
                continue
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            try:
                previous = int(metadata.get("max_iterations"))
            except Exception:
                previous = max_base
            found[str(iid)] = max(found.get(str(iid), 0), previous)
    return found

def maxiter500_terminal_from_errors(path):
    p = Path(path)
    done = set()
    if not p.exists():
        return done
    with p.open(errors="ignore") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            if (
                metadata.get("max_iterations") == 500
                and "MaxIterationsReached" in str(row.get("error") or "")
                and (row.get("instance_id") or row.get("id"))
            ):
                done.add(str(row.get("instance_id") or row.get("id")))
    return done

def read_state(path):
    p = Path(path)
    state = {}
    if not p.exists():
        return state
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("instance_id\t"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            iid, fail_count, next_max, updated_at = parts[:4]
            try:
                state[iid] = {
                    "fail_count": int(fail_count),
                    "next_max": int(next_max),
                    "updated_at": updated_at,
                }
            except Exception:
                continue
    return state

def write_state(path, state):
    p = Path(path)
    lines = ["instance_id\tfail_count\tnext_max_iterations\tupdated_at"]
    for iid in sorted(state):
        row = state[iid]
        lines.append(f"{iid}\t{row['fail_count']}\t{row['next_max']}\t{row.get('updated_at','')}")
    p.write_text("\n".join(lines) + "\n")

all_ids = read_ids(select_all)
done = completed_from_jsonl(orig_run)
seed = {}
for base in [Path(full_recovery_dir), Path(out_dir)]:
    if base.exists():
        for output in base.rglob("output.jsonl"):
            done |= completed_from_jsonl(output)
        for errors in base.rglob("output_errors.jsonl"):
            done |= maxiter500_terminal_from_errors(errors)
            for iid, previous in maxiter_seed_from_errors(errors).items():
                seed[iid] = max(seed.get(iid, 0), previous)

state = read_state(state_path)
changed = False
for iid, previous in seed.items():
    if iid in done or iid in state:
        continue
    state[iid] = {
        "fail_count": attempts_before_tail,
        "next_max": previous + max_step,
        "updated_at": "seeded_from_previous_output_errors",
    }
    changed = True
for iid in list(state):
    if iid in done:
        del state[iid]
        changed = True
if changed:
    write_state(state_path, state)

import os
import re
import subprocess
lock_dir = Path(os.environ.get("LOCK_DIR", ""))
locked = set()
if lock_dir.exists():
    for lock in lock_dir.glob("*.lock"):
        meta = lock / "meta.txt"
        if not meta.exists():
            continue
        for line in meta.read_text(errors="ignore").splitlines():
            if line.startswith("instance_id="):
                locked.add(line.split("=", 1)[1])
                break

active_running = set()
try:
    proc = subprocess.run(["ps", "-eo", "args="], text=True, capture_output=True, timeout=10)
    for cmdline in proc.stdout.splitlines():
        if "benchmarks.swebench.run_infer" not in cmdline or "generation_recovery_case_" not in cmdline:
            continue
        match = re.search(r"generation_recovery_case_([A-Za-z0-9]+)__([A-Za-z0-9]+)_([0-9]+)_maxiter", cmdline)
        if match:
            active_running.add(f"{match.group(1)}__{match.group(2)}-{match.group(3)}")
except Exception:
    active_running = set()
locked |= active_running

image_by_id = {}
with Path(manifest).open(newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        iid = row.get("instance_id")
        image = row.get("remote_image") or row.get("image") or row.get("base_image") or row.get("image_ref")
        if iid and image:
            image_by_id[iid] = image

pending = [iid for iid in all_ids if iid not in done and iid not in locked]
urgent_retry = [iid for iid in pending if 0 < state.get(iid, {}).get("fail_count", 0) < attempts_before_tail]
normal = [iid for iid in pending if iid not in state]
tail = [iid for iid in pending if state.get(iid, {}).get("fail_count", 0) >= attempts_before_tail]

queue = urgent_retry + normal + tail
chunk = queue[:chunk_size]

Path(chunk_select).write_text("\n".join(chunk) + ("\n" if chunk else ""))
Path(chunk_images).write_text("\n".join(image_by_id[iid] for iid in chunk if iid in image_by_id) + ("\n" if chunk else ""))
meta = ["instance_id\tqueue_reason\tfail_count\tnext_max_iterations"]
for iid in chunk:
    if iid in urgent_retry:
        reason = "maxiter_immediate_retry"
    elif iid in tail:
        reason = "maxiter_tail_retry"
    else:
        reason = "normal_pending"
    row = state.get(iid, {})
    meta.append(f"{iid}\t{reason}\t{row.get('fail_count', 0)}\t{row.get('next_max', max_base)}")
Path(chunk_meta).write_text("\n".join(meta) + ("\n" if chunk else ""))

print(
    f"total={len(all_ids)} done={len([iid for iid in all_ids if iid in done])} "
    f"pending={len(pending)} urgent_retry={len(urgent_retry)} normal_pending={len(normal)} "
    f"maxiter_tail_pending={len(tail)} active_running={len(active_running)} chunk={len(chunk)}"
)
if chunk:
    print("chunk_ids=" + ",".join(chunk))
PY
}

case_state() {
  local instance_id="$1"
  queue_python case_state "$instance_id" <<'PY'
import sys
from pathlib import Path

root, select_all, manifest, orig_run, full_recovery_dir, out_dir, state_path, chunk_size, max_base, max_step, attempts_before_tail, command, iid = sys.argv[1:]
max_base = int(max_base)
state = {}
p = Path(state_path)
if p.exists():
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("instance_id\t"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                try:
                    state[parts[0]] = (int(parts[1]), int(parts[2]))
                except Exception:
                    pass
fail_count, next_max = state.get(iid, (0, max_base))
print(f"{fail_count}\t{next_max}")
PY
}

update_case_state() {
  local instance_id="$1"
  local fail_count="$2"
  local next_max="$3"
  queue_python update_case_state "$instance_id" "$fail_count" "$next_max" "$(date -Is)" <<'PY'
import sys
from pathlib import Path

root, select_all, manifest, orig_run, full_recovery_dir, out_dir, state_path, chunk_size, max_base, max_step, attempts_before_tail, command, iid, fail_count, next_max, now = sys.argv[1:]
fail_count = int(fail_count)
next_max = int(next_max)
p = Path(state_path)
state = {}
if p.exists():
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("instance_id\t"):
                continue
            parts = line.split("\t")
            if len(parts) >= 4:
                state[parts[0]] = parts[1:4]
if fail_count <= 0:
    state.pop(iid, None)
else:
    state[iid] = [str(fail_count), str(next_max), now]
lines = ["instance_id\tfail_count\tnext_max_iterations\tupdated_at"]
for key in sorted(state):
    lines.append(f"{key}\t{state[key][0]}\t{state[key][1]}\t{state[key][2]}")
p.write_text("\n".join(lines) + "\n")
PY
}

run_status() {
  local note="$1"
  local instance_id="$2"
  queue_python run_status "$note" "$instance_id" <<'PY'
import json
import sys
from pathlib import Path
from benchmarks.swebench import constants
from benchmarks.utils.patch_utils import remove_files_from_patch

root, select_all, manifest, orig_run, full_recovery_dir, out_dir, state_path, chunk_size, max_base, max_step, attempts_before_tail, command, note, iid = sys.argv[1:]
base = Path(out_dir)
status = "missing"
if base.exists():
    dirs = [p for p in base.rglob("*") if p.is_dir() and note in p.name]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs:
        output = d / "output.jsonl"
        if output.exists():
            for line in output.read_text(errors="ignore").splitlines():
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if str(row.get("instance_id") or row.get("id")) == iid:
                    test_result = row.get("test_result")
                    patch = test_result.get("git_patch", "") if isinstance(test_result, dict) else ""
                    if not patch:
                        for key in ("model_patch", "git_patch", "patch", "diff"):
                            if isinstance(row.get(key), str) and row[key].strip():
                                patch = row[key]
                                break
                    production_patch = remove_files_from_patch(patch, constants.SETUP_FILES_TO_REMOVE)
                    if production_patch.strip():
                        status = "success"
                        print(status)
                        raise SystemExit
                    status = "empty_patch"
        errors = d / "output_errors.jsonl"
        if errors.exists():
            for line in errors.read_text(errors="ignore").splitlines():
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if str(row.get("instance_id") or row.get("id")) != iid:
                    continue
                err = str(row.get("error") or "")
                status = "maxiter" if "MaxIterationsReached" in err else "error"
print(status)
PY
}

verify_images() {
  local chunk_images="$1"
  local missing=0
  while IFS= read -r image; do
    [[ -n "$image" ]] || continue
    if ! docker image inspect "$image" >/dev/null 2>&1; then
      log "MISSING_IMAGE $image"
      missing=$((missing + 1))
    fi
  done < "$chunk_images"
  return "$missing"
}

cleanup_after_case() {
  local instance_id="$1"
  local image_token="${instance_id/__/_1776_}"
  local container_id image
  while IFS= read -r container_id; do
    [[ -n "$container_id" ]] || continue
    image="$(docker inspect -f '{{.Config.Image}}' "$container_id" 2>/dev/null || true)"
    if [[ "$image" == *"$image_token"* ]]; then
      log "stopping finished case container=$container_id instance=$instance_id image=$image"
      docker stop -t 10 "$container_id" >/dev/null 2>&1 || true
    fi
  done < <(docker ps -q --filter name=agent-server-)
  docker image prune -f >/dev/null 2>&1 || true
  timeout 900 docker builder prune -af >/dev/null 2>&1 || true
}

run_case_once() {
  local instance_id="$1"
  local max_iterations="$2"
  local select_file="$3"
  local stamp="$4"
  local note="qwen36_baseline_pre_ca_rewind_299_generation_recovery_case_${instance_id//[^A-Za-z0-9]/_}_maxiter${max_iterations}_${stamp}"
  local run_log="$LOG_DIR/run_${note}.log"
  printf '%s\n' "$instance_id" > "$select_file"
  log "launching case=$instance_id note=$note max_iterations=$max_iterations select=$select_file" >&2
  {
    echo "started_at=$(date -Is)"
    echo "note=$note"
    echo "instance_id=$instance_id"
    echo "max_iterations=$max_iterations"
    echo "docker_host=$DOCKER_HOST"
    cd "$BENCH"
    .venv/bin/python -m benchmarks.swebench.run_infer "$LLM_CONFIG" \
      --dataset princeton-nlp/SWE-bench_Lite \
      --split test \
      --workspace docker \
      --max-iterations "$max_iterations" \
      --num-workers 1 \
      --note "$note" \
      --output-dir "$OUT_DIR" \
      --n-critic-runs 1 \
      --critic finish_with_patch \
      --select "$select_file" \
      --max-retries 0
    echo "finished_at=$(date -Is)"
  } 2>&1 | tee -a "$run_log" >&2 || true
  run_status "$note" "$instance_id"
}

process_case() {
  local instance_id="$1"
  local case_idx="$2"
  local stamp="$3"
  local select_file="$CHUNK_DIR/case_${case_idx}_${instance_id//[^A-Za-z0-9]/_}_${stamp}.txt"
  local state_line fail_count max_iterations local_fail status next_max
  if ! acquire_case_lock "$instance_id"; then
    return 0
  fi
  state_line="$(case_state "$instance_id")"
  fail_count="${state_line%%$'\t'*}"
  # Historical state may contain 300 or 700+ from the retired retry policy.
  # Every newly launched baseline attempt now uses the fixed 500-step budget.
  max_iterations="$MAX_ITERATIONS_BASE"
  if [[ "$fail_count" -ge "$MAXITER_ATTEMPTS_BEFORE_TAIL" ]]; then
    fail_count=0
  fi
  local_fail="$fail_count"

  while true; do
    status="$(run_case_once "$instance_id" "$max_iterations" "$select_file" "$(date +%Y%m%d_%H%M%S)")"
    cleanup_after_case "$instance_id"
    if [[ "$status" == "success" ]]; then
      update_case_state "$instance_id" 0 "$MAX_ITERATIONS_BASE"
      log "case_success instance=$instance_id"
      release_case_lock "$instance_id"
      return 0
    fi

    if [[ "$status" == "maxiter" ]]; then
      update_case_state "$instance_id" 0 "$MAX_ITERATIONS_BASE"
      log "case_maxiter500_unresolved instance=$instance_id max_iterations=$max_iterations ca_rewind_eligible=true"
      release_case_lock "$instance_id"
      return 0
    fi

    update_case_state "$instance_id" "$MAXITER_ATTEMPTS_BEFORE_TAIL" "$max_iterations"
    log "case_nonmax_failure_tail instance=$instance_id status=$status next_max_iterations=$max_iterations"
    release_case_lock "$instance_id"
    return 0
  done
}

export LOCK_DIR

log "started root=$ROOT docker_host=$DOCKER_HOST chunk_size=$CHUNK_SIZE maxiter_step=$MAX_ITERATIONS_STEP maxiter_attempts_before_tail=$MAXITER_ATTEMPTS_BEFORE_TAIL conversation_timeout=$CONVERSATION_TIMEOUT lock_dir=$LOCK_DIR"
pass=1
chunk_idx=1
while true; do
  stamp="$(date +%Y%m%d_%H%M%S)"
  worker_slug="${WORKER_ID//[^A-Za-z0-9_.-]/_}"
  chunk_select="$CHUNK_DIR/${worker_slug}_pass_${pass}_chunk_${chunk_idx}_${stamp}.txt"
  chunk_images="$CHUNK_DIR/${worker_slug}_pass_${pass}_chunk_${chunk_idx}_${stamp}.images.txt"
  summary="$(write_chunk "$chunk_select" "$chunk_images")"
  log "$summary"

  chunk_count="$(wc -l < "$chunk_select")"
  if [[ "$chunk_count" -eq 0 ]]; then
    log "all selected recovery cases have output.jsonl records; exiting"
    break
  fi

  if ! verify_images "$chunk_images"; then
    log "missing required base image in main Docker; sleeping before retry"
    sleep 120
    continue
  fi

  case_idx=1
  while IFS= read -r instance_id; do
    [[ -n "$instance_id" ]] || continue
    process_case "$instance_id" "${pass}_${chunk_idx}_${case_idx}" "$stamp"
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$pass" "$chunk_idx" "$instance_id" >> "$STATE"
    case_idx=$((case_idx + 1))
  done < "$chunk_select"

  chunk_idx=$((chunk_idx + 1))
  if [[ "$chunk_idx" -gt 10000 ]]; then
    pass=$((pass + 1))
    chunk_idx=1
    log "starting retry pass=$pass after sleep=$SLEEP_AFTER_EMPTY"
    sleep "$SLEEP_AFTER_EMPTY"
  fi
done
