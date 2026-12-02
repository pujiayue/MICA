#!/usr/bin/env bash
set -uo pipefail

docker_socket="unix:///tmp/xdg-run-1016-datasets/docker.sock"
xdg_runtime="/tmp/xdg-run-1016-datasets"
runner="openhands_swebench_lite/scripts/run_official_verified_test_recovery_20260725.py"
log_dir="openhands_swebench_verified/runs/official_qwen36_verified_test_recovery_20260725/_queue_logs"

wait_and_launch() {
  local previous_pid="$1"
  local first_image="$2"
  local select_file="$3"
  local llm_config="$4"
  local output_log="$5"

  while kill -0 "$previous_pid" 2>/dev/null; do
    sleep 30
  done
  while ! DOCKER_HOST="$docker_socket" docker image inspect "$first_image" >/dev/null 2>&1; do
    sleep 30
  done

  printf '%s launching continuation %s\n' "$(date --iso-8601=seconds)" "$select_file" >>"$output_log"
  python -u "$runner" \
    --select "$select_file" \
    --llm-config "$llm_config" \
    --docker-host "$docker_socket" \
    --xdg-runtime-dir "$xdg_runtime" >>"$output_log" 2>&1
}

wait_and_launch \
  3073810 \
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-8621:latest" \
  "openhands_swebench_verified/config/recovery_gpu01_continuation_20260728.txt" \
  ".llm_config/qwen36_local_mica_docker.json" \
  "$log_dir/recovery_gpu01_continuation_20260728.log" &

wait_and_launch \
  3113784 \
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-8721:latest" \
  "openhands_swebench_verified/config/recovery_gpu45_continuation_20260728.txt" \
  ".llm_config/qwen36_local_mica_docker_8012.json" \
  "$log_dir/recovery_gpu45_continuation_20260728.log" &

wait_and_launch \
  3073815 \
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-9230:latest" \
  "openhands_swebench_verified/config/recovery_a6000_continuation_20260728.txt" \
  ".llm_config/qwen36_159_mica_direct.json" \
  "$log_dir/recovery_a6000_continuation_20260728.log" &

wait
