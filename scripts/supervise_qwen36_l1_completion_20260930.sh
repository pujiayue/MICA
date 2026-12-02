#!/usr/bin/env bash
set -euo pipefail

CODE=/root/MICA/code_ready
ROOT=/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921
OUT="$ROOT/completion_20260930"
SERVICE="$CODE/scripts/supervise_qwen36_new_l1_services.sh"
CACHE="$CODE/scripts/prepare_qwen36_frozen_mi_cache.sh"
EVAL="$CODE/scripts/supervise_mica_official_eval_group.sh"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
STATUS="$OUT/supervisor.status"
mkdir -p "$OUT" "$ROOT/runtime/tmp" "$ROOT/runtime/cache" "$ROOT/runtime/torchinductor"
exec 9>"$OUT/supervisor.lock"
flock -n 9 || exit 0
cd "$CODE"
export LD_LIBRARY_PATH=/root/data/mica_runtime/conda/mica-py312/lib
export PATH=/root/data/mica_runtime/venvs/vllm-server/bin:$PATH
export TMPDIR="$ROOT/runtime/tmp"
export XDG_CACHE_HOME="$ROOT/runtime/cache"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/runtime/torchinductor"
export PIP_NO_INDEX=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

status() {
  printf 'updated_at=%s\nphase=%s\nnote=%s\n' "$(date -Is)" "$1" "$2" >"$STATUS.$$"
  mv "$STATUS.$$" "$STATUS"
}

alive_pidfile() {
  [[ -s "$1" ]] && kill -0 "$(<"$1")" 2>/dev/null
}

[[ -s "$OUT/selection_manifest.json" ]] || { status blocked missing_selection; exit 2; }
for arm in agentracer llmjudge; do
  [[ -s "$OUT/${arm}_missing.json" ]] || { status blocked "missing_${arm}_selection"; exit 2; }
done

for attempt in 1 2 3; do
  [[ -s "$ROOT/frozen_mi_cache/manifest.json" ]] && break
  if ! alive_pidfile "$ROOT/probe_cache.pid"; then
    status mi_cache_start "attempt=$attempt; direct hooks; frozen 64-case source"
    bash "$CACHE" >>"$OUT/mi_cache.log" 2>&1 &
  fi
  status mi_cache_wait "attempt=$attempt; waiting for real attention and hidden-state probes"
  while alive_pidfile "$ROOT/probe_cache.pid"; do
    [[ -s "$ROOT/frozen_mi_cache/manifest.json" ]] && break
    sleep 30
  done
done
[[ -s "$ROOT/frozen_mi_cache/manifest.json" ]] || {
  status blocked "MI cache did not freeze after three attempts; inspect probe_cache.status"
  exit 3
}
"$PY" - "$ROOT/frozen_mi_cache" /root/data1/models/Qwen3.6-35B-A3B <<'PY'
import sys
from mica.probes.frozen_probe_cache import validate_frozen_probe_cache
validate_frozen_probe_cache(sys.argv[1], model_name=sys.argv[2])
PY
status mi_cache_ready "immutable direct MI evidence validated"

if ! alive_pidfile "$ROOT/runtime/service.pid"; then
  status act_service_start "BF16 TP=2 on GPU0,1; same model and original vLLM flags"
  bash "$SERVICE" >>"$OUT/service.log" 2>&1 &
fi
ready=0
for _ in {1..240}; do
  if curl --noproxy '*' -fsS --max-time 4 -H 'Authorization: Bearer token-mica' \
      http://127.0.0.1:8000/v1/models | grep -Fq '"id":"/root/data1/models/Qwen3.6-35B-A3B"'; then
    ready=1
    break
  fi
  alive_pidfile "$ROOT/runtime/service.pid" || break
  sleep 5
done
[[ "$ready" == 1 ]] || { status blocked "Act service failed; inspect runtime/act.log"; exit 4; }

status generation "running only 36 AgentTracer and 25 LLMJudge missing/empty cases"
MICA_L1_TASK_FILE="$OUT/agentracer_missing.json" \
MICA_L1_OUTPUT_DIR="$OUT/agentracer" \
  bash "$CODE/scripts/launch_qwen36_new_l1.sh" agentracer >>"$OUT/agentracer.stdout.log" 2>&1 &
at_pid=$!
MICA_L1_TASK_FILE="$OUT/llmjudge_missing.json" \
MICA_L1_OUTPUT_DIR="$OUT/llmjudge" \
  bash "$CODE/scripts/launch_qwen36_new_l1.sh" llmjudge >>"$OUT/llmjudge.stdout.log" 2>&1 &
judge_pid=$!
at_rc=0
judge_rc=0
wait "$at_pid" || at_rc=$?
wait "$judge_pid" || judge_rc=$?
[[ "$at_rc" == 0 && "$judge_rc" == 0 ]] || {
  status blocked "generation launcher exit codes: AgentTracer=$at_rc LLMJudge=$judge_rc"
  exit 5
}

status export "merging prior nonempty patches with missing-only continuations"
python3 "$CODE/scripts/finalize_qwen36_l1_completion_20260930.py" >>"$OUT/export.log" 2>&1 || {
  status blocked "64-case nonempty export failed; inspect export.log"
  exit 6
}
status official_eval "CPU official SWE-Lite eval for both complete 64-case arms"
SELECT="$ROOT/frozen_source/unresolved.json" \
PREDICTIONS_ROOT="$OUT/predictions" \
OUTPUT_ROOT="$OUT/official_eval" \
MODELS=qwen36-35b-a3b-new-l1-agentracer-test64-completed,qwen36-35b-a3b-new-l1-llmjudge-test64-completed \
  bash "$EVAL" >>"$OUT/official_eval.log" 2>&1 || {
  status blocked "official eval failed; inspect official_eval.log"
  exit 7
}
[[ -s "$OUT/official_eval/OFFICIAL_COMPLETE" ]] || {
  status blocked "official eval returned without completion marker"
  exit 8
}
status complete "both 64-case official evals finished"
