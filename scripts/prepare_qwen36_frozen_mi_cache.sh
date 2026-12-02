#!/usr/bin/env bash
set -euo pipefail

CODE=/root/MICA/code_ready
ROOT=/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921
SOURCE="$ROOT/frozen_source"
MODEL=/root/data1/models/Qwen3.6-35B-A3B
OUTPUT="$ROOT/frozen_mi_cache"
SKILLS=/root/data1/experiments/qwen36_35b_a3b_skills_training/artifacts/qwen36_35b_a3b/swe_lite
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
VLLM_PY=/root/data/mica_runtime/venvs/vllm-server/bin/python
STATUS="$ROOT/probe_cache.status"
export PATH=/root/data/mica_runtime/venvs/vllm-server/bin:$PATH
cd "$CODE"
mkdir -p "$ROOT/logs" "$OUTPUT/staging" "$ROOT/calibration"
exec 9>"$ROOT/probe_cache.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$ROOT/probe_cache.pid"
child=""

write_status() {
  local phase="$1" note="$2" temporary
  temporary="$STATUS.$$"
  printf 'updated_at=%s\nphase=%s\nnote=%s\n' "$(date -Is)" "$phase" "$note" >"$temporary"
  mv "$temporary" "$STATUS"
}

cleanup() {
  if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
    kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 "$child" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$child" 2>/dev/null || true
  fi
  rm -f "$ROOT/probe_cache.pid"
}
trap cleanup EXIT INT TERM

wait_hook() {
  local url="$1" kind="$2"
  for _ in {1..180}; do
    if "$PY" - "$url" "$kind" "$MODEL" <<'PY' >/dev/null 2>&1
import json,pathlib,sys,urllib.request
url,kind,model=sys.argv[1:]
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(url.rstrip('/')+'/health',timeout=4) as response:
 row=json.loads(response.read())
observed=str(pathlib.Path(str(row.get('model') or '')).resolve())
expected=str(pathlib.Path(model).resolve())
assert row.get('status')=='ok' and row.get('model_loaded') is True
assert row.get('evidence')=='direct_model_internal' and row.get('probe')==kind
assert int(row.get('tensor_parallel_size') or 0)==2 and observed==expected
PY
    then
      return 0
    fi
    kill -0 "$child" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}

stop_hook() {
  kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true
  for _ in {1..60}; do
    kill -0 "$child" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$child" 2>/dev/null || true
  wait "$child" 2>/dev/null || true
  child=""
  for _ in {1..60}; do
    [[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' | wc -l)" == 0 ]] && break
    sleep 2
  done
}

collect_probe() {
  local mode="$1" port="$2" kind="$3" log
  log="$ROOT/logs/probe_${mode}.log"
  if [[ -s "$OUTPUT/staging/${mode}.jsonl" ]] && \
     [[ "$(wc -l <"$OUTPUT/staging/${mode}.jsonl")" -ge 64 ]]; then
    write_status "qwen36_${mode}_cache_resume" "existing rows will be hash-validated and missing rows resumed"
  fi
  write_status "qwen36_${mode}_service" "loading same-model direct hook with TP=2"
  setsid env CUDA_VISIBLE_DEVICES=0,1 NCCL_IB_DISABLE=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$VLLM_PY" "$CODE/scripts/hookllm_server.py" \
      --mode "$mode" --port "$port" --model-path "$MODEL" \
      --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-model-len 8192 \
      --attention-config auto --hidden-layers 8,16,24 \
      --hook-dir "$ROOT/hooks/${mode}" >>"$log" 2>&1 &
  child=$!
  if ! wait_hook "http://127.0.0.1:$port" "$kind"; then
    write_status "qwen36_${mode}_blocked" "direct TP=2 hook failed to become healthy; inspect $log"
    return 1
  fi
  write_status "qwen36_${mode}_collect" "collecting immutable same-model evidence for both frozen locators"
  env -u MICA_FROZEN_MI_CACHE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY" "$CODE/scripts/precompute_frozen_mi_cache.py" collect \
      --source-root "$SOURCE" --model "$MODEL" --output-dir "$OUTPUT" \
      --probe "$mode" --hook-url "http://127.0.0.1:$port" --required-tp 2 \
      --hidden-baseline-candidates "$SKILLS/l2_calibration/candidate_entropy_train.jsonl" \
      --hidden-baseline-trajectories "$SKILLS/work/trajectories" \
      >>"$log" 2>&1
  stop_hook
}

model_marker="$MODEL/.verified_995ad96eacd98c81ed38be0c5b274b04031597b0"
[[ -f "$model_marker" ]] || {
  write_status qwen36_preflight_blocked "missing $model_marker"
  exit 3
}
for required in \
  "$SOURCE/unresolved.json" \
  "$SOURCE/diagnoses/agenttracer/results.jsonl" \
  "$SOURCE/diagnoses/llm_judge/results.jsonl" \
  "$SKILLS/frozen_manifest.json" "$SKILLS/ARTIFACT_AUDIT.json"; do
  [[ -s "$required" ]] || { write_status qwen36_preflight_blocked "missing $required"; exit 3; }
done

if [[ -s "$OUTPUT/manifest.json" ]]; then
  "$PY" - "$OUTPUT" "$MODEL" <<'PY'
import sys
from mica.probes.frozen_probe_cache import validate_frozen_probe_cache
validate_frozen_probe_cache(sys.argv[1],model_name=sys.argv[2])
PY
  write_status qwen36_probe_cache_frozen "existing cache passed immutable hash validation"
  exit 0
fi

collect_probe attention 8011 attention
collect_probe hidden_states 8012 hidden_state
write_status qwen36_probe_cache_finalize "validating full locator-step coverage and freezing hashes"
"$PY" "$CODE/scripts/precompute_frozen_mi_cache.py" finalize \
  --source-root "$SOURCE" --model "$MODEL" --output-dir "$OUTPUT" \
  >>"$ROOT/logs/probe_cache_finalize.log" 2>&1
"$PY" "$CODE/scripts/convert_entropy_calibration_for_new_l1.py" \
  --input "$SKILLS/l2_calibration/frozen_entropy_threshold.json" \
  --output "$ROOT/calibration/frozen_multisignal_gate.json" \
  --model qwen36-35b-a3b --dataset swe_lite \
  >>"$ROOT/logs/probe_cache_finalize.log" 2>&1
write_status qwen36_probe_cache_frozen "direct attention/hidden evidence frozen; entropy calibration adapted from train only"
