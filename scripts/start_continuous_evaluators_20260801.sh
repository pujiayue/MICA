#!/usr/bin/env bash
set -euo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
OLD_QUEUE="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
FULLSET_GATE="$QUEUE/gate/verified_lite_gaia_all_models_methods_complete"
HYBRID_30REPO_IDS="$PROJECT/data/splits/hybridgym_issuelocalize_30repos/all_cases_30repos.txt"
mkdir -p "$QUEUE/logs" "$OLD_QUEUE/eval/lite_official" \
  "$OLD_QUEUE/eval/verified_official" \
  "$OLD_QUEUE/eval/hybridgym_issuelocalize_official"
DATASET_DOCKER_HOST="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"
DATASET_XDG_RUNTIME="${MICA_DATASET_XDG_RUNTIME_DIR:-/tmp/xdg-run-1016-datasets}"

core_gate_ready=0
if [[ -f "$QUEUE/gate/qwen36_core_binary_ready" ]] \
    && grep -qx ready "$QUEUE/gate/qwen36_core_binary_ready"; then
  core_gate_ready=1
fi

if [[ "${SKIP_QUEUE_REFRESH:-0}" != "1" ]]; then
  python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" \
    >"$QUEUE/logs/initial_queue_manifest.log" 2>&1
fi

if [[ "$core_gate_ready" == "0" ]] \
  && ! pgrep -af "incremental_eval_completed_cases.py.*qwen36_lite_queue_20260801" \
  >/dev/null; then
  env DOCKER_HOST="$DATASET_DOCKER_HOST" SWE_EVAL_DOCKER_HOST="$DATASET_DOCKER_HOST" \
    XDG_RUNTIME_DIR="$DATASET_XDG_RUNTIME" SWE_EVAL_XDG_RUNTIME_DIR="$DATASET_XDG_RUNTIME" \
    nohup python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
      --dataset princeton-nlp/SWE-bench_Lite --split test --timeout 1800 \
      --poll-seconds 60 --generation-root "$OLD_QUEUE/outputs/lite" \
      --eval-root "$OLD_QUEUE/eval/lite_official" \
      --select "$QUEUE/shards/qwen36_core/lite.all.txt" \
      --run-id-prefix qwen36_lite_queue_20260801 \
      >"$QUEUE/logs/qwen36_lite_official_eval.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QUEUE/logs/qwen36_lite_official_eval.pid"
fi

if [[ "$core_gate_ready" == "0" ]] \
  && ! pgrep -af "incremental_eval_completed_cases.py.*generation-root $OLD_QUEUE/outputs/verified" \
  >/dev/null; then
  env DOCKER_HOST="$DATASET_DOCKER_HOST" SWE_EVAL_DOCKER_HOST="$DATASET_DOCKER_HOST" \
    XDG_RUNTIME_DIR="$DATASET_XDG_RUNTIME" SWE_EVAL_XDG_RUNTIME_DIR="$DATASET_XDG_RUNTIME" \
    nohup python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
      --dataset princeton-nlp/SWE-bench_Verified --split test --timeout 1800 \
      --poll-seconds 60 --generation-root "$OLD_QUEUE/outputs/verified" \
      --eval-root "$OLD_QUEUE/eval/verified_official" \
      --select "$QUEUE/shards/qwen36_core/verified.all.txt" \
      --run-id-prefix qwen36_verified_queue_20260801 \
      >"$QUEUE/logs/qwen36_verified_official_eval.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QUEUE/logs/qwen36_verified_official_eval.pid"
fi

if [[ -f "$FULLSET_GATE" ]] \
  && grep -qx ready "$FULLSET_GATE" \
  && ! pgrep -af "incremental_hybridgym_issuelocalize_eval.py.*poll-seconds" \
    >/dev/null; then
  nohup python -u "$PROJECT/scripts/incremental_hybridgym_issuelocalize_eval.py" \
    --generation-root "$OLD_QUEUE/outputs/hybridgym_issuelocalize" \
    --eval-root "$OLD_QUEUE/eval/hybridgym_issuelocalize_official" \
    --select "$HYBRID_30REPO_IDS" \
    --poll-seconds 60 \
    >"$QUEUE/logs/qwen36_hybrid_official_eval.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QUEUE/logs/qwen36_hybrid_official_eval.pid"
fi

printf 'continuous evaluators ready\n'
