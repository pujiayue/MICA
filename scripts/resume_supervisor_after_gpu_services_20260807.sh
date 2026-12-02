#!/usr/bin/env bash
set -uo pipefail

# Official evaluators are incremental and safe to pause.  Resume them at idle
# I/O priority only after the newly assigned GPU4/5 Qwen3.6 service is healthy,
# so cold model loading and generation keep precedence.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
LOG="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801/logs/deferred_supervisor_20260807.log"
for _ in $(seq 1 720); do
  if curl --noproxy '*' -fsS --max-time 3 -H 'Authorization: Bearer token-mica' \
      http://127.0.0.1:8014/v1/models >/dev/null 2>&1; then
    printf '[%s] GPU4/5 Qwen3.6 healthy; defer evaluators 10 minutes\n' "$(date -Is)" >>"$LOG"
    sleep 600
    exec ionice -c3 nice -n 10 bash \
      "$ROOT/mica_project/scripts/continuous_experiment_supervisor_20260801.sh"
  fi
  sleep 5
done
printf '[%s] GPU4/5 service did not become healthy within one hour\n' "$(date -Is)" >>"$LOG"
exit 3
