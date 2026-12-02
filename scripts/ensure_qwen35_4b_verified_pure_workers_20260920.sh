#!/usr/bin/env bash
set -euo pipefail

ROOT=/new_disk4/jiayue_pu/MICA
DATA=/new_disk1/jiayue_pu_data
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
RUNNER="$ROOT/code_ready/scripts/run_qwen35_4b_verified_pure_mini50_20260920.py"
OUT="$DATA/qwen35_4b_verified_mini50_pure_20260920"

[[ -s "$OUT/protocol.json" && ! -e "$OUT/PAUSE" && ! -e "$OUT/.complete" ]] || exit 0
exec 8>"$OUT/extra_workers_ensure.lock"
flock -n 8 || exit 0

agentracer_done=$(find "$OUT/jobs/agentracer" -mindepth 2 -maxdepth 2 -name complete.json 2>/dev/null | wc -l)
judge_done=$(find "$OUT/jobs/llm_judge" -mindepth 2 -maxdepth 2 -name complete.json 2>/dev/null | wc -l)
(( agentracer_done < 28 || judge_done < 28 )) || exit 0

# Port ordering matches the immutable case runner. These are GPUs 0-5 only.
ports=(8022 8018 8023 8024 8025 8019 8022 8018 8024 8019 8023 8025)
for lane in "${!ports[@]}"; do
  port=${ports[$lane]}
  if pgrep -f "^$PY -u $RUNNER --worker $lane$" >/dev/null; then
    continue
  fi
  if ! curl --noproxy '*' -fsS --max-time 4 -H 'Authorization: Bearer token-mica' \
       "http://127.0.0.1:$port/v1/models" 2>/dev/null |
       python3 -c 'import sys,json; assert json.load(sys.stdin)["data"][0]["id"] == "Qwen3.5-4B"' 2>/dev/null; then
    printf '%s lane=%s port=%s state=model_not_ready\n' "$(date -Is)" "$lane" "$port" >>"$OUT/extra_workers_ensure.log"
    continue
  fi
  setsid "$PY" -u "$RUNNER" --worker "$lane" >>"$OUT/lane${lane}.log" 2>&1 </dev/null 8>&- &
  printf '%s lane=%s port=%s state=restarted pid=%s\n' "$(date -Is)" "$lane" "$port" "$!" >>"$OUT/extra_workers_ensure.log"
done
