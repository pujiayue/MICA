#!/usr/bin/env bash
set -uo pipefail

INTERVAL_SECONDS="${INTERVAL_SECONDS:-30}"
RUN_ROOT="${RUN_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300/baseline/gptoss20b-swe-lite-full300-base-seed20260727}"
PREBUILD_STATUS="${PREBUILD_STATUS:-/root/data/mica_experiments/swebench_lite_prebuild/rolling_supervisor.status}"
DOWNLOAD_STATUS="${DOWNLOAD_STATUS:-/root/data/mica_experiments/model_downloads/qwen3.5-4b/download.status}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/yingboyun_lite_pipeline_monitor}"
METRICS="$LOG_ROOT/metrics.tsv"
LATEST="$LOG_ROOT/latest.status"
PID_FILE="$LOG_ROOT/monitor.pid"
LOCK_FILE="$LOG_ROOT/monitor.lock"

mkdir -p "$LOG_ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another pipeline monitor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

cleanup() {
  rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'exit 0' TERM INT

field() {
  local file="$1" key="$2"
  sed -n "s/^${key}=//p" "$file" 2>/dev/null | head -1
}

count_files() {
  find "$1" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

vllm_metric() {
  local port="$1" metric="$2"
  curl -fsS --max-time 3 "http://127.0.0.1:$port/metrics" 2>/dev/null | \
    awk -v name="$metric" '$0 ~ "^" name "\\{" {total += $2} END {printf "%.0f", total + 0}'
}

if [[ ! -s "$METRICS" ]]; then
  printf 'timestamp\tgpu0_util\tgpu0_mem_mib\tgpu0_power_w\tgpu1_util\tgpu1_mem_mib\tgpu1_power_w\tdone\tfailed\tclaims\tgpu0_state\tgpu0_case\tgpu1_state\tgpu1_case\tvllm0_running\tvllm0_requests\tvllm0_prompt_tokens\tvllm0_generation_tokens\tvllm1_running\tvllm1_requests\tvllm1_prompt_tokens\tvllm1_generation_tokens\tprebuild_state\tdurable_prebuilt\tdownload_state\tqwen_shards\tqwen_incomplete_bytes\tdata_free_gib\tdind_free_gib\n' \
    > "$METRICS"
fi

while true; do
  timestamp="$(date -Is)"
  mapfile -t gpu_rows < <(nvidia-smi \
    --query-gpu=utilization.gpu,memory.used,power.draw \
    --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  IFS=',' read -r gpu0_util gpu0_mem gpu0_power <<< "${gpu_rows[0]:-0,0,0}"
  IFS=',' read -r gpu1_util gpu1_mem gpu1_power <<< "${gpu_rows[1]:-0,0,0}"

  done_count="$(count_files "$RUN_ROOT/state/done")"
  failed_count="$(count_files "$RUN_ROOT/state/failed")"
  claim_count="$(count_files "$RUN_ROOT/state/claims")"
  gpu0_state="$(field "$RUN_ROOT/workers/gpu0/worker.status" state)"
  gpu0_case="$(field "$RUN_ROOT/workers/gpu0/worker.status" instance_id)"
  gpu1_state="$(field "$RUN_ROOT/workers/gpu1/worker.status" state)"
  gpu1_case="$(field "$RUN_ROOT/workers/gpu1/worker.status" instance_id)"
  gpu0b_state="$(field "$RUN_ROOT/workers/gpu0b/worker.status" state)"
  gpu0b_case="$(field "$RUN_ROOT/workers/gpu0b/worker.status" instance_id)"
  gpu0b_pid="$(field "$RUN_ROOT/workers/gpu0b/worker.status" pid)"
  gpu1b_state="$(field "$RUN_ROOT/workers/gpu1b/worker.status" state)"
  gpu1b_case="$(field "$RUN_ROOT/workers/gpu1b/worker.status" instance_id)"
  gpu1b_pid="$(field "$RUN_ROOT/workers/gpu1b/worker.status" pid)"

  vllm0_running="$(vllm_metric 8010 'vllm:num_requests_running')"
  vllm0_requests="$(vllm_metric 8010 'vllm:request_success_total')"
  vllm0_prompt="$(vllm_metric 8010 'vllm:prompt_tokens_total')"
  vllm0_generation="$(vllm_metric 8010 'vllm:generation_tokens_total')"
  vllm1_running="$(vllm_metric 8011 'vllm:num_requests_running')"
  vllm1_requests="$(vllm_metric 8011 'vllm:request_success_total')"
  vllm1_prompt="$(vllm_metric 8011 'vllm:prompt_tokens_total')"
  vllm1_generation="$(vllm_metric 8011 'vllm:generation_tokens_total')"

  prebuild_state="$(field "$PREBUILD_STATUS" state)"
  durable_prebuilt="$(field "$PREBUILD_STATUS" durable_prebuilt)"
  download_state="$(field "$DOWNLOAD_STATUS" state)"
  qwen_shards="$(field "$DOWNLOAD_STATUS" shards)"
  qwen_incomplete_bytes="$(field "$DOWNLOAD_STATUS" incomplete_bytes)"
  data_free_gib="$(df -Pk /root/data | awk 'NR == 2 {printf "%d", $4 / 1024 / 1024}')"
  dind_free_gib="$(df -Pk /var/ebcloud/ed05e508-50f0-410a-b38d-673ec8173635/dind | awk 'NR == 2 {printf "%d", $4 / 1024 / 1024}')"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$timestamp" "$gpu0_util" "$gpu0_mem" "$gpu0_power" \
    "$gpu1_util" "$gpu1_mem" "$gpu1_power" "$done_count" \
    "$failed_count" "$claim_count" "$gpu0_state" "$gpu0_case" \
    "$gpu1_state" "$gpu1_case" "$vllm0_running" "$vllm0_requests" \
    "$vllm0_prompt" "$vllm0_generation" "$vllm1_running" \
    "$vllm1_requests" "$vllm1_prompt" "$vllm1_generation" \
    "$prebuild_state" "$durable_prebuilt" "$download_state" \
    "$qwen_shards" "$qwen_incomplete_bytes" "$data_free_gib" \
    "$dind_free_gib" >> "$METRICS"

  tmp="$LATEST.tmp.$$"
  printf 'updated_at=%s\npid=%s\ninterval_seconds=%s\nbaseline_done=%s\nbaseline_failed=%s\nbaseline_claims=%s\ngpu0_state=%s\ngpu0_case=%s\ngpu0_util=%s\ngpu0_requests=%s\ngpu0b_state=%s\ngpu0b_case=%s\ngpu0b_pid=%s\ngpu1_state=%s\ngpu1_case=%s\ngpu1_util=%s\ngpu1_requests=%s\ngpu1b_state=%s\ngpu1b_case=%s\ngpu1b_pid=%s\nprebuild_state=%s\ndurable_prebuilt=%s\nqwen_download_state=%s\nqwen_shards=%s\nqwen_incomplete_bytes=%s\ndata_free_gib=%s\ndind_free_gib=%s\nmetrics=%s\n' \
    "$timestamp" "$$" "$INTERVAL_SECONDS" "$done_count" \
    "$failed_count" "$claim_count" "$gpu0_state" "$gpu0_case" \
    "$gpu0_util" "$vllm0_requests" "$gpu0b_state" "$gpu0b_case" \
    "$gpu0b_pid" "$gpu1_state" "$gpu1_case" "$gpu1_util" \
    "$vllm1_requests" "$gpu1b_state" "$gpu1b_case" "$gpu1b_pid" "$prebuild_state" \
    "$durable_prebuilt" "$download_state" "$qwen_shards" \
    "$qwen_incomplete_bytes" "$data_free_gib" "$dind_free_gib" \
    "$METRICS" > "$tmp"
  mv -f "$tmp" "$LATEST"
  sleep "$INTERVAL_SECONDS"
done
