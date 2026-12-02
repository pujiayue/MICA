#!/usr/bin/env bash
set -euo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
while ! curl --noproxy "*" -fsS --max-time 5 \
  -H "Authorization: Bearer token-mica" \
  http://127.0.0.1:8010/v1/models >/dev/null; do
  sleep 20
done

worker_count="$(
  ps -eo ppid=,args= |
    awk '$1 == 1 && /run_official_299_generation_recovery_chunks_20260720[.]sh/ {count++} END {print count + 0}'
)"
if [[ "$worker_count" -ge 2 ]]; then
  exit 0
fi

cd "$ROOT"
exec env \
  WORKER_ID=gpu01_official_lite_20260725 \
  LLM_CONFIG=.llm_config/qwen36_local_mica_docker.json \
  MAX_ITERATIONS_BASE=500 \
  MAX_ITERATIONS_STEP=200 \
  CHUNK_SIZE=5 \
  bash openhands_swebench_lite/scripts/run_official_299_generation_recovery_chunks_20260720.sh
