#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
OLD_QUEUE="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
FULL_METHOD_GATE="$QUEUE/gate/verified_lite_gaia_all_models_methods_complete"
DOCKER_SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"

lane="${1:?lane 0, 1, or 2 is required}"
hybrid_tail="${QWEN36_HYBRID_TAIL:-0}"
case "$lane" in
  0)
    core_config=".llm_config/qwen36_local_mica_docker.json"
    hybrid_config=".llm_config/qwen36_local_mica_docker_hybrid.json"
    ;;
  1)
    core_config=".llm_config/qwen36_local_mica_docker_8012.json"
    hybrid_config=".llm_config/qwen36_local_mica_docker_8012_hybrid.json"
    ;;
  2)
    core_config=".llm_config/qwen36_159_mica_direct.json"
    hybrid_config=".llm_config/qwen36_159_mica_direct_hybrid.json"
    ;;
  *)
    printf 'invalid lane: %s\n' "$lane" >&2
    exit 2
    ;;
esac

mkdir -p "$QUEUE/logs" "$QUEUE/runtime_shards"
log="$QUEUE/logs/qwen36_core_lane${lane}.log"

export DOCKER_HOST="$DOCKER_SOCKET"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export OPENHANDS_SUPPRESS_BANNER=1
export GAIA_DATASET_ROOT="/new_disk1/jiayue_pu_data/datasets/GAIA"
export GAIA_IMAGE_TARGET="binary-minimal"
export CONVERSATION_TIMEOUT="10800"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

log_line() {
  printf '[%s] [lane%s] %s\n' "$(date -Is)" "$lane" "$*" | tee -a "$log"
}

run_swe() {
  local short="$1"
  local dataset="$2"
  local select="$QUEUE/shards/qwen36_core/${short}.lane${lane}.txt"
  [[ -s "$select" ]] || return 0
  local stamp
  stamp="$(date +%Y%m%dT%H%M%S)"
  log_line "start dataset=$short cases=$(wc -l <"$select")"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer "$core_config" \
      --workspace docker --num-workers 2 --n-critic-runs 1 --max-retries 0 \
      --select "$select" --output-dir "$OLD_QUEUE/outputs/$short" \
      --note "qwen36_continuous_${short}_lane${lane}_${stamp}" \
      --dataset "$dataset" --split test --max-iterations 500 \
      --critic finish_with_production_patch
  ) >>"$log" 2>&1 || log_line "dataset=$short pass returned nonzero; requeue by evidence ledger"

  local eval_root="$OLD_QUEUE/eval/${short}_official"
  python "$ROOT/openhands_swebench_lite/scripts/materialize_maxiter500_unresolved.py" \
    --generation-root "$OLD_QUEUE/outputs/$short" \
    --eval-root "$eval_root" --select "$select" --dataset "$dataset" \
    >>"$log" 2>&1 || log_line "dataset=$short maxiter materialization deferred"
}

run_gaia() {
  local select="$QUEUE/shards/qwen36_core/gaia.lane${lane}.txt"
  [[ -s "$select" ]] || return 0
  local stamp
  stamp="$(date +%Y%m%dT%H%M%S)"
  log_line "start dataset=gaia cases=$(wc -l <"$select")"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.gaia.run_infer "$core_config" \
      --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 0 \
      --select "$select" --output-dir "$OLD_QUEUE/outputs/gaia" \
      --note "qwen36_continuous_gaia_lane${lane}_${stamp}" \
      --dataset gaia-benchmark/GAIA --level 2023_all --split validation \
      --max-iterations 500 --critic pass --enable-condenser \
      --condenser-max-size 240 --condenser-keep-first 2
  ) >>"$log" 2>&1 || log_line "dataset=gaia pass returned nonzero; requeue by evidence ledger"
}

run_hybrid_chunk() {
  [[ -f "$FULL_METHOD_GATE" ]] || return 0
  local source="$QUEUE/shards/qwen36_hybrid/issuelocalize.lane${lane}.txt"
  [[ -s "$source" ]] || return 0
  local chunk="$QUEUE/runtime_shards/hybrid.lane${lane}.$(date +%Y%m%dT%H%M%S).txt"
  sed -n '1,100p' "$source" >"$chunk"
  local stamp
  stamp="$(date +%Y%m%dT%H%M%S)"
  log_line "start dataset=hybrid pilot-chunk cases=$(wc -l <"$chunk")"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.hybridgym_issuelocalize.run_infer \
      "$hybrid_config" --workspace docker --num-workers 2 \
      --n-critic-runs 1 --max-retries 0 --select "$chunk" \
      --output-dir "$OLD_QUEUE/outputs/hybridgym_issuelocalize" \
      --note "qwen36_hybrid_unique_lane${lane}_${stamp}" \
      --dataset /new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw \
      --split train --max-iterations 30 --critic finish_with_patch \
      --enable-condenser --condenser-max-size 160 --condenser-keep-first 2
  ) >>"$log" 2>&1 || log_line "dataset=hybrid chunk returned nonzero; requeue by evidence ledger"
}

trap 'log_line "received stop signal"; exit 0' TERM INT
log_line "continuous Qwen3.6 core lane started"
while true; do
  python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" \
    >>"$log" 2>&1 || { log_line "queue refresh failed"; sleep 60; continue; }
  if grep -qx ready "$QUEUE/gate/qwen36_core_binary_ready"; then
    if [[ "$hybrid_tail" == "1" ]]; then
      run_hybrid_chunk
      sleep 30
      continue
    else
      log_line "Qwen3.6 core binary gate reached; lane handoff ready"
      exit 0
    fi
  fi
  run_swe verified princeton-nlp/SWE-bench_Verified
  run_swe lite princeton-nlp/SWE-bench_Lite
  run_gaia
  python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" \
    >>"$log" 2>&1 || true
  # Hybrid is intentionally not used as filler work.  It is released only by
  # the 42-arm Verified/Lite/GAIA full-method gate.
  [[ -f "$FULL_METHOD_GATE" ]] && run_hybrid_chunk
  sleep 30
done
