#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
QUEUE_ROOT="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
SHARD_ROOT="$QUEUE_ROOT/shards"
OUTPUT_ROOT="$QUEUE_ROOT/outputs"
LOG_ROOT="$QUEUE_ROOT/logs"
SECRET_FILE="$ROOT/.secrets/gaia.env"
DOCKER_SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"
# SWE-bench benefits from two agents per TP=2 endpoint: while one case waits on
# Docker I/O, the other can submit inference. GAIA remains at one because two
# simultaneous Search MCP containers previously caused startup timeouts.
AGENT_WORKERS="${AGENT_WORKERS_PER_ENDPOINT:-2}"

worker_index="${1:?worker index 0, 1, or 2 is required}"
llm_config="${2:?LLM config path is required}"
wait_pid="${3:-0}"
worker_name="worker${worker_index}"
worker_log="$LOG_ROOT/${worker_name}.log"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"

log() {
  printf '[%s] [%s] %s\n' "$(date -Is)" "$worker_name" "$*" | tee -a "$worker_log"
}

if [[ -f "$SECRET_FILE" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$SECRET_FILE"
  set +a
fi

export DOCKER_HOST="$DOCKER_SOCKET"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138"
export OPENHANDS_SUPPRESS_BANNER=1
export GAIA_DATASET_ROOT="/new_disk1/jiayue_pu_data/datasets/GAIA"
export GAIA_IMAGE_TARGET="binary-minimal"
export CONVERSATION_TIMEOUT="10800"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

trap 'log "received stop signal"; exit 0' TERM INT

wait_for_previous_queue() {
  if [[ "$wait_pid" == "0" ]]; then
    return
  fi
  while [[ -r "/proc/$wait_pid/cmdline" ]] &&
        tr '\0' ' ' <"/proc/$wait_pid/cmdline" | grep -q "continue_verified_after_recovery_20260728.sh"; do
    log "waiting for current Verified queue pid=$wait_pid"
    sleep 60
  done
}

run_phase() {
  local phase="$1"
  local module="$2"
  shift 2
  # A *_retry phase reuses the original selection and output directory.
  # The official evaluator skips successful first-pass cases, so only prior
  # failures remain and are effectively moved to the tail.
  local dataset_phase="${phase%_retry}"
  local select_file="$SHARD_ROOT/${dataset_phase}.${worker_name}.txt"
  local output_dir="$OUTPUT_ROOT/$dataset_phase"
  local note="qwen36_full_${dataset_phase}_${worker_name}_20260728"
  local failures=0
  local phase_workers="$AGENT_WORKERS"

  if [[ "$dataset_phase" == "gaia" ]]; then
    phase_workers=1
  fi

  if [[ ! -s "$select_file" ]]; then
    log "phase=$phase empty shard; skip"
    return
  fi

  while (( failures < 2 )); do
    log "phase=$phase start select=$select_file"
    (
      cd "$BENCH"
      "$BENCH/.venv/bin/python" -m "$module" "$llm_config" \
        --workspace docker \
        --num-workers "$phase_workers" \
        --n-critic-runs 1 \
        --max-retries 0 \
        --select "$select_file" \
        --output-dir "$output_dir" \
        --note "$note" \
        "$@"
    ) >>"$worker_log" 2>&1
    rc=$?
    if (( rc == 0 )); then
      log "phase=$phase command complete"
      return
    fi
    failures=$((failures + 1))
    log "phase=$phase process failure rc=$rc retry=$failures/2"
    sleep 60
  done
  log "phase=$phase deferred after repeated process failures; continuing to next phase"
}

archive_phase_errors_for_tail_retry() {
  local phase="$1"
  local dataset_phase="${phase%_retry}"
  local note="qwen36_full_${dataset_phase}_${worker_name}_20260728"
  local output_dir="$OUTPUT_ROOT/$dataset_phase"
  local record_dir="$QUEUE_ROOT/records/error_ledgers/$dataset_phase/$worker_name"
  local run_dir
  local error_file
  local attempt_file
  local filtered_file
  local stamp

  mkdir -p "$record_dir"
  stamp="$(date +%Y%m%dT%H%M%S)"
  while IFS= read -r -d '' run_dir; do
    error_file="$run_dir/output_errors.jsonl"
    if [[ -s "$error_file" ]]; then
      # Moving (rather than deleting) the ledger both preserves the exact
      # failure record.
      mv "$error_file" \
        "$record_dir/output_errors.${stamp}.$(basename "$run_dir").jsonl"
      log "phase=$phase archived error ledger for queue-tail retry: $error_file"
    fi

    # Resume state is derived from output.critic_attempt_N.jsonl, not from
    # output_errors.jsonl.  Preserve its exact error rows separately and
    # atomically rewrite the live attempt ledger with successful rows only;
    # the failed IDs then become pending in the queue-tail retry pass.
    for attempt_file in "$run_dir"/output.critic_attempt_*.jsonl; do
      [[ -f "$attempt_file" ]] || continue
      if jq -e 'select(.error != null)' "$attempt_file" >/dev/null 2>&1; then
        jq -c 'select(.error != null)' "$attempt_file" >> \
          "$record_dir/attempt_errors.${stamp}.$(basename "$run_dir").jsonl"
        filtered_file="${attempt_file}.success_only.tmp"
        jq -c 'select(.error == null)' "$attempt_file" >"$filtered_file"
        mv "$filtered_file" "$attempt_file"
        log "phase=$phase removed archived infra-error rows from resume ledger: $attempt_file"
      fi
    done
  done < <(find "$output_dir" -type d -name "*${note}*" -print0 2>/dev/null)
}

run_cycle() {
  # GAIA uses one pre-built generic runtime, so it keeps the GPU endpoints
  # occupied while the separate prebuild lanes prepare per-case SWE runtimes.
  run_phase \
    gaia benchmarks.gaia.run_infer \
    --dataset gaia-benchmark/GAIA \
    --level 2023_all \
    --split validation \
    --max-iterations 500 \
    --critic pass \
    --enable-condenser \
    --condenser-max-size 240 \
    --condenser-keep-first 2

  archive_phase_errors_for_tail_retry gaia
  run_phase \
    gaia_retry benchmarks.gaia.run_infer \
    --dataset gaia-benchmark/GAIA \
    --level 2023_all \
    --split validation \
    --max-iterations 500 \
    --critic pass \
    --enable-condenser \
    --condenser-max-size 240 \
    --condenser-keep-first 2

  if [[ -f "$QUEUE_ROOT/verified_bases_staged" ]]; then
    run_phase \
      verified benchmarks.swebench.run_infer \
      --dataset princeton-nlp/SWE-bench_Verified \
      --split test \
      --max-iterations 500 \
      --critic finish_with_production_patch
    archive_phase_errors_for_tail_retry verified
    run_phase \
      verified_retry benchmarks.swebench.run_infer \
      --dataset princeton-nlp/SWE-bench_Verified \
      --split test \
      --max-iterations 500 \
      --critic finish_with_production_patch
  else
    log "phase=verified waiting for new-disk base-image staging; defer"
  fi

  run_phase \
    lite benchmarks.swebench.run_infer \
    --dataset princeton-nlp/SWE-bench_Lite \
    --split test \
    --max-iterations 500 \
    --critic finish_with_production_patch

  "$BENCH/.venv/bin/python" \
    "$ROOT/mica_project/scripts/snapshot_lite_failures_20260728.py" \
    --output-root "$OUTPUT_ROOT/lite" \
    --ledger "$QUEUE_ROOT/records/lite_first_pass_failures.${worker_name}.jsonl" \
    --worker "$worker_name" >>"$worker_log" 2>&1

  archive_phase_errors_for_tail_retry lite
  run_phase \
    lite_retry benchmarks.swebench.run_infer \
    --dataset princeton-nlp/SWE-bench_Lite \
    --split test \
    --max-iterations 500 \
    --critic finish_with_production_patch

  run_phase \
    hybridgym_issuelocalize benchmarks.hybridgym_issuelocalize.run_infer \
    --dataset /new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw \
    --split train \
    --max-iterations 30 \
    --critic finish_with_patch \
    --disable-condenser

  archive_phase_errors_for_tail_retry hybridgym_issuelocalize
  run_phase \
    hybridgym_issuelocalize_retry benchmarks.hybridgym_issuelocalize.run_infer \
    --dataset /new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw \
    --split train \
    --max-iterations 30 \
    --critic finish_with_patch \
    --disable-condenser
}

wait_for_previous_queue
log "persistent full-baseline queue activated"
while true; do
  run_cycle
  log "all phases traversed; sleeping before resumability pass"
  sleep 300
done
