#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
QUEUE_ROOT="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
LOG="$QUEUE_ROOT/logs/baseline_image_monitor.log"
LOCK="$QUEUE_ROOT/logs/baseline_image_monitor.lock"
NEW_DOCKER="unix:///tmp/xdg-run-1016-datasets/docker.sock"
INTERVAL="${MONITOR_INTERVAL_SECONDS:-600}"

mkdir -p "$QUEUE_ROOT/logs"
exec 9>"$LOCK"
flock -n 9 || exit 0

while true; do
  {
    printf '\n[%s]\n' "$(date -Is)"

    printf 'gpu='
    nvidia-smi \
      --query-gpu=index,utilization.gpu,memory.used \
      --format=csv,noheader,nounits 2>/dev/null |
      awk '{gsub(/, /,":"); printf "%s%s", sep, $0; sep=","} END {print ""}'

    printf 'api='
    sep=""
    for port in 8010 8014 18010; do
      code="$(
        curl --noproxy '*' -sS \
          -H 'Authorization: Bearer token-mica' \
          -o /dev/null -w '%{http_code}' --max-time 5 \
          "http://127.0.0.1:${port}/v1/models" 2>/dev/null || true
      )"
      printf '%s%s:%s' "$sep" "$port" "${code:-000}"
      sep=","
    done
    printf '\n'

    printf 'active_evaluators='
    for worker in 0 1 2; do
      count="$(
        pgrep -af "benchmarks\\..*run_infer .*worker${worker}\\.txt" 2>/dev/null |
          wc -l
      )"
      printf 'worker%s:%s,' "$worker" "$count"
    done
    printf '\n'

    printf 'workers='
    for worker in 0 1 2; do
      if pgrep -f "run_full_baseline_worker_20260728.sh ${worker} " \
          >/dev/null 2>&1; then
        printf 'worker%s:up,' "$worker"
      else
        printf 'worker%s:down,' "$worker"
      fi
    done
    printf '\n'

    printf 'archived_infra_errors='
    for worker in 0 1 2; do
      count="$(
        find "$QUEUE_ROOT/records/error_ledgers" -type f \
          -path "*/worker${worker}/*" -name '*.jsonl' -print0 2>/dev/null |
          xargs -0 -r jq -r '.instance_id // empty' 2>/dev/null |
          sort -u | wc -l
      )"
      printf 'worker%s:%s,' "$worker" "$count"
    done
    printf '\n'

    printf 'runtime_prebuild='
    for lane in 0 1 2; do
      if pgrep -f "prebuild_full_swe_runtimes_20260728.sh ${lane}" \
          >/dev/null 2>&1; then
        printf 'lane%s:active,' "$lane"
      elif [[ -f "$QUEUE_ROOT/logs/runtime_prebuild/lane${lane}.status" ]]; then
        printf 'lane%s:finished,' "$lane"
      else
        printf 'lane%s:down,' "$lane"
      fi
    done
    printf '\n'

    printf 'hybridgym_scope=issuelocalize-only:runtime-ready\n'

    printf 'gaia_rows='
    for worker in 0 1 2; do
      output="$(
        find "$QUEUE_ROOT/outputs/gaia" -type f -name output.jsonl \
          -path "*worker${worker}*" -print -quit 2>/dev/null
      )"
      if [[ -n "$output" ]]; then
        printf 'worker%s:%s,' "$worker" "$(wc -l <"$output")"
      else
        printf 'worker%s:0,' "$worker"
      fi
    done
    printf '\n'

    image_ids="$(
      DOCKER_HOST="$NEW_DOCKER" docker images -q --no-trunc 2>/dev/null |
        sort -u | wc -l
    )"
    printf 'new_docker_unique_images=%s\n' "$image_ids"

    if [[ -f "$QUEUE_ROOT/verified_bases_staged" ]]; then
      printf 'verified_bases_staged=yes\n'
    else
      printf 'verified_bases_staged=no\n'
    fi

    if [[ -f "$QUEUE_ROOT/prebuild/hybridgym_and_swe_repair.json" ]]; then
      jq -r \
        '"prebuild_finished_at=" + (.finished_at // "unknown"),
         "prebuild_failed=" +
         (([
           (.swe_repair // {} | to_entries[] |
             select(.value.valid_new != true) | .key),
           (.hybridgym // {} | to_entries[] |
             select(.value.valid != true) | .key)
         ] | join(",")))' \
        "$QUEUE_ROOT/prebuild/hybridgym_and_swe_repair.json" 2>/dev/null
    fi

    df -B1 /new_disk4 /new_disk1 2>/dev/null |
      awk 'NR>1 {printf "disk=%s:used=%s:avail=%s\n",$6,$3,$4}'

    if pgrep -af 'docker (system |image |builder )?prune' >/dev/null 2>&1; then
      printf 'prune_process=DETECTED\n'
    else
      printf 'prune_process=none\n'
    fi
  } >>"$LOG" 2>&1

  sleep "$INTERVAL"
done
