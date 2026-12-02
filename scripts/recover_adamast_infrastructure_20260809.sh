#!/usr/bin/env bash
set -uo pipefail

# Recover only AdaMAST rows invalidated by repository/Docker/LLM transport
# infrastructure. The Python runner treats existing error-free predictions as
# complete, archives every new attempt, and blocks official evaluation while
# any invalid row remains.

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_comparisons_corrected_20260808"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8014_official_unresolved.yaml"
LATEST="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest"
PROTOCOL="$PROJECT/data/splits/verified_mini_protocol_20260801"
MINI_PARQUET="/new_disk1/jiayue_pu_data/datasets/SWE-Bench/verified-mini/test-00000-of-00001.parquet"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
RUNNER="$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

mkdir -p "$OUT/logs"
snapshot="$OUT/recovery_snapshot_before_20260809"
if [[ ! -e "$snapshot" ]]; then
  mkdir -p "$snapshot/verified_mini" "$snapshot/lite"
  cp -a "$OUT/arms/verified_mini/adamast_inspired/generation/." \
    "$snapshot/verified_mini/"
  cp -a "$OUT/arms/lite/adamast_inspired/generation/." \
    "$snapshot/lite/"
fi

run_verified() {
  "$PY" "$RUNNER" \
    --config "$CONFIG" --mini-parquet "$MINI_PARQUET" \
    --test-ids "$PROTOCOL/test_unresolved_frozen.txt" \
    --taxonomy "$LATEST/training/verified_train50/adaptive_taxonomy.json" \
    --output-dir "$OUT/arms/verified_mini/adamast_inspired/generation" \
    --infrastructure-retries 2 \
    >>"$OUT/logs/verified_mini_adamast_recovery_20260809.log" 2>&1
}

run_lite() {
  "$PY" "$RUNNER" \
    --config "$CONFIG" \
    --tasks-json "$PROJECT/data/swebench_lite_tasks.json" \
    --test-ids "$QUEUE/mica/latest/lite_test_unresolved.txt" \
    --forbidden-test-ids "$PROJECT/data/splits/lite_test.json" \
    --taxonomy "$LATEST/training/lite_train/adaptive_taxonomy.json" \
    --output-dir "$OUT/arms/lite/adamast_inspired/generation" \
    --benchmark swebench_lite --infrastructure-retries 2 \
    >>"$OUT/logs/lite_adamast_recovery_20260809.log" 2>&1
}

run_verified & verified_pid=$!
run_lite & lite_pid=$!
verified_rc=0; lite_rc=0
wait "$verified_pid" || verified_rc=$?
wait "$lite_pid" || lite_rc=$?
printf '%s\tverified_mini=%s\tlite=%s\n' \
  "$(date -Is)" "$verified_rc" "$lite_rc" \
  >>"$OUT/logs/adamast_recovery_status.tsv"

# Re-enter the corrected comparison coordinator. It waits for existing
# AgentTracer/LLM-Judge writers, reruns only any still-invalid AdaMAST rows,
# and applies the official-evaluation validity gate.
exec bash "$PROJECT/scripts/launch_qwen36_comparisons_gpu45_20260807.sh"
