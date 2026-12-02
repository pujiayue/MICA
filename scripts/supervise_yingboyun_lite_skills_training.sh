#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_lite_skills_training}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-/root/data/mica_experiments/yingboyun_lite_official_eval}"
TERMINAL_HISTORY_ROOT="${TERMINAL_HISTORY_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_failed_rerun/baseline/gptoss20b-swe-lite-failed-rerun-after-qwen-base-seed20260727}"
SPLIT_ROOT="$REPO_ROOT/data/splits/skills_train_mini50_protocol_20260824"
TRAIN_IDS="$SPLIT_ROOT/swe_lite_train150.txt"
TEST_IDS="$SPLIT_ROOT/swe_lite_test150.txt"
DATASET_JSON="$REPO_ROOT/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
MANAGER="$REPO_ROOT/scripts/manage_yingboyun_lite_skills_training.py"
RUNNER="$REPO_ROOT/scripts/run_ca_rewind_loop.py"
SKILL_TRANSACTION_BACKFILL="$REPO_ROOT/scripts/backfill_yingboyun_successful_analysis_skills.py"
PERSIST="$REPO_ROOT/scripts/persist_swebench_lite_agent_images.sh"
HOOK_SERVER="$REPO_ROOT/scripts/hookllm_server.py"
RESULTS_UPDATER="$REPO_ROOT/scripts/update_yingboyun_experiment_results_latest.py"
RECORD_ROOT="/root/data/swebench_lite_official_images/.agent_prebuild_oci/records"
VLLM_VENV="/root/data/mica_runtime/venvs/vllm-server"
TRAIN_PYTHON="$REPO_ROOT/integrations/openhands-benchmarks/.venv/bin/python"
CONDA_LIB="/root/data/mica_runtime/conda/mica-py312/lib"
POLL_SECONDS="${POLL_SECONDS:-60}"
RETRY_SECONDS="${RETRY_SECONDS:-60}"
MAX_CASE_ATTEMPTS="${MAX_CASE_ATTEMPTS:-20}"
MODEL_SEQUENCE="${MODEL_SEQUENCE:-gptoss20b qwen35_4b}"
FOUR_GPU_LAYOUT="${FOUR_GPU_LAYOUT:-0}"
PREFETCH_NEXT_IMAGE="${PREFETCH_NEXT_IMAGE:-1}"
ADOPT_HEALTHY_MODEL_STACK="${ADOPT_HEALTHY_MODEL_STACK:-1}"
SKIP_ORDINARY_REMAINING="${SKIP_ORDINARY_REMAINING:-0}"
SKIP_PREPARE_EXISTING="${SKIP_PREPARE_EXISTING:-0}"
SKIP_OFFICIAL_GATE="${SKIP_OFFICIAL_GATE:-0}"
WORKER_ONLY="${WORKER_ONLY:-0}"
PARALLEL_GT_LANES="${PARALLEL_GT_LANES:-1}"
LANE_INDEX="${LANE_INDEX:-0}"
LANE_COUNT="${LANE_COUNT:-1}"
ARTIFACT_BASE="${ARTIFACT_BASE:-$ROOT/artifacts}"
ACT_PORT="${ACT_PORT:-8000}"
ATTENTION_PORT="${ATTENTION_PORT:-8011}"
HIDDEN_PORT="${HIDDEN_PORT:-8012}"
ANALYSIS_PORT="${ANALYSIS_PORT:-8003}"
ACT_GPU="${ACT_GPU:-0}"
ACT_GPU_MEMORY_UTILIZATION="${ACT_GPU_MEMORY_UTILIZATION:-0.85}"
ACT_MAX_MODEL_LEN="${ACT_MAX_MODEL_LEN:-131072}"
ATTENTION_GPU="${ATTENTION_GPU:-1}"
if [[ "$FOUR_GPU_LAYOUT" == 1 ]]; then
  HIDDEN_GPU="${HIDDEN_GPU:-2}"
  AUX_GPU="${AUX_GPU:-3}"
  HOOK_GPU_MEMORY_UTILIZATION="${HOOK_GPU_MEMORY_UTILIZATION:-0.85}"
  ANALYSIS_BASE_URL="http://127.0.0.1:${ANALYSIS_PORT}/v1"
else
  HIDDEN_GPU="${HIDDEN_GPU:-1}"
  AUX_GPU=""
  HOOK_GPU_MEMORY_UTILIZATION="${HOOK_GPU_MEMORY_UTILIZATION:-0.42}"
  ANALYSIS_BASE_URL="http://127.0.0.1:${ACT_PORT}/v1"
fi
LANE_SUFFIX=""
if (( LANE_COUNT > 1 )); then
  LANE_SUFFIX=".lane${LANE_INDEX}"
fi
STATUS="$ROOT/supervisor.status"
LOG="$ROOT/supervisor.log"
PID_FILE="$ROOT/supervisor.pid"
LOCK_FILE="${SUPERVISOR_LOCK_FILE:-$ROOT/supervisor.lock}"
QUARANTINE_ROOT="$ROOT/quarantine"

CURRENT_MODEL=""
CURRENT_PHASE="waiting_for_official_eval"
CURRENT_TASK=""
CURRENT_ARTIFACT=""
CURRENT_SERVICES=""
CURRENT_CONFIG=""

mkdir -p "$ROOT" "$QUARANTINE_ROOT"
if ! [[ "$LANE_INDEX" =~ ^[0-9]+$ && "$LANE_COUNT" =~ ^[1-9][0-9]*$ ]] || \
   (( LANE_INDEX < 0 || LANE_INDEX >= LANE_COUNT )); then
  echo "invalid lane geometry index=$LANE_INDEX count=$LANE_COUNT" >&2
  exit 2
fi
if [[ "$PARALLEL_GT_LANES" != 1 && "$PARALLEL_GT_LANES" != 2 ]]; then
  echo "PARALLEL_GT_LANES must be 1 or 2" >&2
  exit 2
fi
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another Lite skills-training supervisor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

json_count() {
  local key="$1"
  [[ -s "$CURRENT_ARTIFACT/work/training_state.json" ]] || { printf '0\n'; return; }
  python3 - "$CURRENT_ARTIFACT/work/training_state.json" "$key" <<'PY'
import json,sys
value=json.load(open(sys.argv[1])).get(sys.argv[2], [])
print(len(value) if isinstance(value,list) else value)
PY
}

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$BASHPID"
  printf 'updated_at=%s\nstate=%s\npid=%s\nmodel=%s\nphase=%s\ntask=%s\nartifact=%s\nofficial_complete=%s\nordinary_pending=%s\nordinary_retryable=%s\ngt_eligible=%s\ngt_retryable=%s\nsuccessful=%s\nfinal_failed=%s\nnote=%s\nlog=%s\n' \
    "$(date -Is)" "$state" "$BASHPID" "$CURRENT_MODEL" "$CURRENT_PHASE" "$CURRENT_TASK" \
    "$CURRENT_ARTIFACT" "$([[ -e "$OFFICIAL_ROOT/evaluation/OFFICIAL_COMPLETE" ]] && echo 1 || echo 0)" \
    "$(json_count pending)" "$(json_count retryable_ordinary)" \
    "$(json_count ground_truth_eligible)" "$(json_count retryable_ground_truth)" \
    "$(json_count successful)" "$(json_count final_failed)" "$note" "$LOG" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

pid_alive() {
  [[ "${1:-}" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null
}

stop_pid_file() {
  local file="$1" pid cmd
  pid="$(cat "$file" 2>/dev/null || true)"
  pid_alive "$pid" || { rm -f "$file"; return 0; }
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  if [[ "$cmd" != *"vllm"* && "$cmd" != *"hookllm_server.py"* ]]; then
    echo "refusing to stop unexpected pid=$pid command=$cmd" >> "$LOG"
    return 1
  fi
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    pid_alive "$pid" || break
    sleep 2
  done
  if pid_alive "$pid"; then
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$file"
}

stop_current_stack() {
  [[ "${LANE_WORKER_CHILD:-0}" == 1 ]] && return 0
  [[ -n "$CURRENT_SERVICES" ]] || return 0
  stop_pid_file "$CURRENT_SERVICES/act.pid" || true
  stop_pid_file "$CURRENT_SERVICES/analysis.pid" || true
  stop_pid_file "$CURRENT_SERVICES/attention.pid" || true
  stop_pid_file "$CURRENT_SERVICES/hidden_states.pid" || true
}

cleanup() {
  stop_current_stack || true
  rm -f "$PID_FILE"
}
trap 'CURRENT_PHASE=stopped; write_status stopped "termination requested"; cleanup; exit 0' TERM INT
trap 'rm -f "$PID_FILE"' EXIT

block() {
  local note="$1"
  CURRENT_PHASE="blocked"
  write_status blocked "$note"
  echo "[$(date -Is)] BLOCKED $note" >> "$LOG"
  stop_current_stack || true
  python3 -S "$RESULTS_UPDATER" >> "$LOG" 2>&1 || true
  exit 1
}

refresh_docker() {
  local socket
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || return 1
  export DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45
  timeout 8 docker info >/dev/null 2>&1
}

wait_for_official_eval() {
  while true; do
    if [[ -e "$OFFICIAL_ROOT/evaluation/OFFICIAL_COMPLETE" && \
          -s "$OFFICIAL_ROOT/evaluation/summary.json" ]]; then
      if python3 - "$OFFICIAL_ROOT/evaluation/summary.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s.get("all_terminal") is True and s.get("all_binary") is True
assert len(s.get("models") or {}) == 2
for counts in s["models"].values():
    assert counts.get("resolved",0)+counts.get("unresolved",0)==300
    assert counts.get("eval_error",0)==0 and counts.get("pending",0)==0
PY
      then
        return 0
      fi
      block "OFFICIAL_COMPLETE exists but summary is not 600/600 binary"
    fi
    CURRENT_PHASE="waiting_for_official_eval"
    write_status waiting_for_official_eval \
      "skills training starts only after exact official eval completion"
    sleep "$POLL_SECONDS"
  done
}

stop_obsolete_baseline_services() {
  local root file
  for root in \
    /root/data/mica_experiments/gptoss20b_swe_lite_full300/baseline/gptoss20b-swe-lite-full300-base-seed20260727 \
    /root/data/mica_experiments/qwen35_4b_swe_lite_full300/baseline/qwen35-4b-swe-lite-full300-base-seed20260727; do
    for file in "$root/services/gpu0/server.pid" "$root/services/gpu1/server.pid"; do
      stop_pid_file "$file" || block "unexpected process in baseline service pid file $file"
    done
  done
}

wait_http() {
  local url="$1" pid_file="$2" expected="$3"
  for _ in $(seq 1 360); do
    if [[ "$expected" == __HTTP_200__ ]]; then
      curl --noproxy '*' -fsS --max-time 5 "$url" >/dev/null 2>&1 && return 0
    elif curl --noproxy '*' -fsS --max-time 5 "$url" 2>/dev/null | grep -Fq "$expected"; then
      return 0
    fi
    pid_alive "$(cat "$pid_file" 2>/dev/null || true)" || return 1
    sleep 5
  done
  return 1
}

verify_act_identity() {
  local model_path="$1" port="${2:-8000}"
  curl --noproxy '*' -fsS --max-time 10 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:${port}/v1/models" | python3 -c \
    'import json,sys; d=json.load(sys.stdin); expected=sys.argv[1]; assert {x["id"] for x in d["data"]}=={expected}' \
    "$model_path"
}

start_model_stack() {
  local model_key="$1" model_path="$2" tool_parser="$3" reasoning_parser="$4"
  local act_log analysis_log attention_log hidden_log
  local -a act_args analysis_args ports
  CURRENT_SERVICES="$ROOT/models/$model_key/services"
  mkdir -p "$CURRENT_SERVICES"
  if [[ "$ADOPT_HEALTHY_MODEL_STACK" == 1 ]] &&
     pid_alive "$(cat "$CURRENT_SERVICES/act.pid" 2>/dev/null || true)" &&
     pid_alive "$(cat "$CURRENT_SERVICES/attention.pid" 2>/dev/null || true)" &&
     pid_alive "$(cat "$CURRENT_SERVICES/hidden_states.pid" 2>/dev/null || true)" &&
     { [[ "$FOUR_GPU_LAYOUT" != 1 ]] ||
       pid_alive "$(cat "$CURRENT_SERVICES/analysis.pid" 2>/dev/null || true)"; } &&
     curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:${ACT_PORT}/health" >/dev/null &&
     curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:${ATTENTION_PORT}/health" | grep -Fq '"probe": "attention"' &&
     curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:${HIDDEN_PORT}/health" | grep -Fq '"probe": "hidden_state"' &&
     verify_act_identity "$model_path" "$ACT_PORT" &&
     { [[ "$FOUR_GPU_LAYOUT" != 1 ]] ||
       { curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:${ANALYSIS_PORT}/health" >/dev/null &&
         verify_act_identity "$model_path" "$ANALYSIS_PORT"; }; }; then
    CURRENT_PHASE="adopting_healthy_model_stack"
    write_status running "adopted verified existing four-GPU model stack without cold reload"
    printf '[%s] adopted healthy model stack model=%s services=%s\n' \
      "$(date -Is)" "$model_key" "$CURRENT_SERVICES" >> "$LOG"
    return 0
  fi
  stop_current_stack || true
  ports=("$ACT_PORT" "$ATTENTION_PORT" "$HIDDEN_PORT")
  [[ "$FOUR_GPU_LAYOUT" == 1 ]] && ports+=("$ANALYSIS_PORT")
  for port in "${ports[@]}"; do
    if ss -ltn "sport = :$port" | tail -n +2 | grep -q .; then
      block "training port $port is occupied after stopping managed services"
    fi
  done
  act_log="$CURRENT_SERVICES/act.log"
  analysis_log="$CURRENT_SERVICES/analysis.log"
  attention_log="$CURRENT_SERVICES/attention.log"
  hidden_log="$CURRENT_SERVICES/hidden_states.log"
  CURRENT_PHASE="starting_act_service"
  write_status running "starting model-local Act endpoint on GPU${ACT_GPU}"
  act_args=(
    serve "$model_path" --enable-auto-tool-choice --tool-call-parser "$tool_parser"
    --reasoning-parser "$reasoning_parser" --host 127.0.0.1 --port "$ACT_PORT"
    --api-key token-mica --max-model-len "$ACT_MAX_MODEL_LEN" --served-model-name "$model_path"
    --gpu-memory-utilization "$ACT_GPU_MEMORY_UTILIZATION" --max-num-seqs 1 --seed 20260727
  )
  if [[ "$model_key" == qwen35_4b || "$model_key" == qwen35_9b ]]; then
    act_args+=(--language-model-only --enable-prefix-caching --mamba-cache-mode align)
  fi
  nohup setsid env \
    CUDA_VISIBLE_DEVICES="$ACT_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LD_LIBRARY_PATH="$CONDA_LIB" \
    PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/vllm" "${act_args[@]}" \
      >> "$act_log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" > "$CURRENT_SERVICES/act.pid"
  wait_http "http://127.0.0.1:${ACT_PORT}/health" "$CURRENT_SERVICES/act.pid" __HTTP_200__ || \
    block "$model_key Act service failed to become healthy; see $act_log"
  verify_act_identity "$model_path" "$ACT_PORT" || block "$model_key Act service identity mismatch"
  env LITELLM_LOCAL_MODEL_COST_MAP=true "$TRAIN_PYTHON" \
    "$REPO_ROOT/scripts/smoke_openai_tool_server.py" \
    --base-url "http://127.0.0.1:${ACT_PORT}/v1" --model "$model_path" \
    >> "$act_log" 2>&1 || block "$model_key Act tool-call smoke test failed"

  if [[ "$FOUR_GPU_LAYOUT" == 1 ]]; then
    CURRENT_PHASE="starting_analysis_service"
    write_status running "starting same-model CA/locator/judge endpoint on GPU${AUX_GPU}"
    analysis_args=(
      serve "$model_path" --enable-auto-tool-choice --tool-call-parser "$tool_parser"
      --reasoning-parser "$reasoning_parser" --host 127.0.0.1 --port "$ANALYSIS_PORT"
      --api-key token-mica --max-model-len "$ACT_MAX_MODEL_LEN" --served-model-name "$model_path"
      --gpu-memory-utilization "$ACT_GPU_MEMORY_UTILIZATION" --max-num-seqs 1 --seed 20260727
    )
    if [[ "$model_key" == qwen35_4b || "$model_key" == qwen35_9b ]]; then
      analysis_args+=(--language-model-only --enable-prefix-caching --mamba-cache-mode align)
    fi
    nohup setsid env \
      CUDA_VISIBLE_DEVICES="$AUX_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      LD_LIBRARY_PATH="$CONDA_LIB" \
      PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
      "$VLLM_VENV/bin/vllm" "${analysis_args[@]}" \
        >> "$analysis_log" 2>&1 </dev/null 9>&- &
    printf '%s\n' "$!" > "$CURRENT_SERVICES/analysis.pid"
    wait_http "http://127.0.0.1:${ANALYSIS_PORT}/health" "$CURRENT_SERVICES/analysis.pid" __HTTP_200__ || \
      block "$model_key analysis service failed to become healthy; see $analysis_log"
    verify_act_identity "$model_path" "$ANALYSIS_PORT" || block "$model_key analysis service identity mismatch"
  fi

  CURRENT_PHASE="starting_attention_hook"
  write_status running "starting direct attention HookLLM on GPU${ATTENTION_GPU}"
  nohup setsid env \
    CUDA_VISIBLE_DEVICES="$ATTENTION_GPU" PYTHONNOUSERSITE=1 VLLM_USE_V1=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$REPO_ROOT/third_party/vLLM-Hook/vllm_hook_plugins" \
    LD_LIBRARY_PATH="$CONDA_LIB" \
    PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/python" "$HOOK_SERVER" --mode attention --port "$ATTENTION_PORT" \
      --model-path "$model_path" --attention-config auto \
      --hook-dir "$CURRENT_SERVICES/hooks_attention" \
      --gpu-memory-utilization "$HOOK_GPU_MEMORY_UTILIZATION" --max-model-len 8192 \
      >> "$attention_log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" > "$CURRENT_SERVICES/attention.pid"
  wait_http "http://127.0.0.1:${ATTENTION_PORT}/health" "$CURRENT_SERVICES/attention.pid" \
    '"probe": "attention"' || \
    block "$model_key attention HookLLM failed; see $attention_log"

  CURRENT_PHASE="starting_hidden_state_hook"
  write_status running "starting direct hidden-state HookLLM on GPU${HIDDEN_GPU}"
  nohup setsid env \
    CUDA_VISIBLE_DEVICES="$HIDDEN_GPU" PYTHONNOUSERSITE=1 VLLM_USE_V1=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$REPO_ROOT/third_party/vLLM-Hook/vllm_hook_plugins" \
    LD_LIBRARY_PATH="$CONDA_LIB" \
    PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/python" "$HOOK_SERVER" --mode hidden_states --port "$HIDDEN_PORT" \
      --model-path "$model_path" --hidden-layers 8,16,24 \
      --hook-dir "$CURRENT_SERVICES/hooks_hidden_states" \
      --gpu-memory-utilization "$HOOK_GPU_MEMORY_UTILIZATION" --max-model-len 8192 \
      >> "$hidden_log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" > "$CURRENT_SERVICES/hidden_states.pid"
  wait_http "http://127.0.0.1:${HIDDEN_PORT}/health" "$CURRENT_SERVICES/hidden_states.pid" \
    '"probe": "hidden_state"' || \
    block "$model_key hidden-state HookLLM failed; see $hidden_log"

  python3 - "$model_path" "$ATTENTION_PORT" "$HIDDEN_PORT" <<'PY'
import json,os,sys,urllib.request
expected=os.path.realpath(sys.argv[1])
for port,probe in ((int(sys.argv[2]),"attention"),(int(sys.argv[3]),"hidden_state")):
    health=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=10))
    assert health["service"]=="mica-real-mi-hook"
    assert health["evidence"]=="direct_model_internal"
    assert health["probe"]==probe and os.path.realpath(health["model"])==expected
    assert health["probe_config_sha256"] and health["probe_layers"]
PY
  [[ $? -eq 0 ]] || block "$model_key HookLLM health provenance mismatch"

  curl --noproxy '*' -fsS --max-time 240 -H 'Content-Type: application/json' \
    --data '{"prompt":"Task: fix code. Tool: tests failed.","goal_text":"fix code","last_tool_text":"tests failed"}' \
    "http://127.0.0.1:${ATTENTION_PORT}/probe" | python3 -c \
    'import json,math,sys; d=json.load(sys.stdin); assert d.get("_source")=="direct_attention_hook"; assert all(math.isfinite(float(d[k])) for k in ("attention_to_goal","attention_to_last_tool"))' \
    || block "$model_key direct attention probe smoke test failed"
  curl --noproxy '*' -fsS --max-time 240 -H 'Content-Type: application/json' \
    --data '{"prompt":"Task: fix code. Tool: tests failed.","layers":[8,16,24]}' \
    "http://127.0.0.1:${HIDDEN_PORT}/probe" | python3 -c \
    'import json,math,sys; d=json.load(sys.stdin); assert d.get("_source")=="direct_hidden_state_hook"; n=d.get("layer_norms") or {}; assert n and all(math.isfinite(float(v)) for v in n.values())' \
    || block "$model_key direct hidden-state probe smoke test failed"
}

render_config() {
  local model_path="$1" config="$CURRENT_ARTIFACT/work/config${LANE_SUFFIX}.yaml"
  CURRENT_CONFIG="$config"
  MICA_RUNTIME_ROOT="$CURRENT_ARTIFACT/work/runtime" \
  MICA_LLM_MODEL="openai/$model_path" MICA_LLM_BASE_URL="http://127.0.0.1:${ACT_PORT}/v1" \
  MICA_CRITICAL_LLM_BASE_URL="$ANALYSIS_BASE_URL" \
  MICA_ERROR_LOCATOR_BASE_URL="$ANALYSIS_BASE_URL" \
  MICA_JUDGE_LLM_BASE_URL="$ANALYSIS_BASE_URL" \
  MICA_LLM_API_KEY=token-mica MICA_ATTN_HOOK_SERVER_URL="http://127.0.0.1:${ATTENTION_PORT}" \
  MICA_HS_HOOK_SERVER_URL="http://127.0.0.1:${HIDDEN_PORT}" \
    python3 "$REPO_ROOT/scripts/repro/render_mica_config.py" \
      --dataset swe_lite --output "$config" >> "$LOG" 2>&1 || \
    block "$CURRENT_MODEL config rendering failed"
  env LITELLM_LOCAL_MODEL_COST_MAP=true "$TRAIN_PYTHON" - \
    "$config" "$model_path" "$ANALYSIS_BASE_URL" "$ACT_PORT" <<'PY'
import sys,yaml
c=yaml.safe_load(open(sys.argv[1])); model=sys.argv[2]; analysis_url=sys.argv[3]; act_port=sys.argv[4]
assert c["llm"]["act_agent"] == {
 "model":"openai/"+model,"base_url":f"http://127.0.0.1:{act_port}/v1","api_key":"token-mica",
 "max_tokens":8192,"temperature":1.0,"top_p":0.95,"top_k":None,
 "act_max_iterations":500,"obs_max_chars":4000,"obs_smart_truncate":True,
 "condenser_enabled":True,"condenser_max_size":240,"condenser_keep_first":2}
assert c["llm"]["critical_agent"]["temperature"]==0.6
assert c["llm"]["error_locator"]["temperature"]==0.0
assert c["llm"]["judge"]["temperature"]==0.0
assert c["llm"]["critical_agent"]["base_url"]==analysis_url
assert c["llm"]["error_locator"]["base_url"]==analysis_url
assert c["llm"]["judge"]["base_url"]==analysis_url
assert c["probes"]["enabled"] is True
assert c["probes"]["require_direct_internal_hooks"] is True
PY
  [[ $? -eq 0 ]] || block "$CURRENT_MODEL rendered protocol mismatch"
}

update_training_state() {
  local tmp="$CURRENT_ARTIFACT/work/training_state.json.tmp.$BASHPID"
  (
    exec 8>"$CURRENT_ARTIFACT/work/training_state.lock"
    flock -x 8 || exit 1
    python3 "$MANAGER" state --artifact-root "$CURRENT_ARTIFACT" \
      > "$tmp" 2>> "$LOG"
    local rc=$?
    if [[ -s "$tmp" ]] && python3 -m json.tool "$tmp" >/dev/null 2>&1; then
      mv -f "$tmp" "$CURRENT_ARTIFACT/work/training_state.json"
    else
      rm -f "$tmp"
    fi
    exit "$rc"
  )
}

next_task() {
  local phase="$1"
  python3 - "$CURRENT_ARTIFACT/work/training_state.json" "$phase" \
    "$SKIP_ORDINARY_REMAINING" "$CURRENT_ARTIFACT/work/unresolved_tasks.json" \
    "$LANE_INDEX" "$LANE_COUNT" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); phase=sys.argv[2]; skip=sys.argv[3]=="1"
unresolved=json.load(open(sys.argv[4])); lane_index=int(sys.argv[5]); lane_count=int(sys.argv[6])
if isinstance(unresolved,dict):
    unresolved=unresolved.get("tasks") or unresolved.get("instance_ids") or unresolved.get("unresolved") or []
lane_tasks={task for index,task in enumerate(unresolved) if index % lane_count == lane_index}
if phase=="ordinary":
    keys=() if skip else ("pending","retryable_ordinary")
else:
    keys=("ground_truth_eligible","pending","retryable_ground_truth","retryable_ordinary") if skip else ("ground_truth_eligible","retryable_ground_truth")
for key in keys:
    for task in s.get(key) or []:
        if task in lane_tasks:
            print(task)
            raise SystemExit
PY
}

next_task_after_current() {
  local phase="$1" current="$2"
  python3 - "$CURRENT_ARTIFACT/work/training_state.json" "$phase" "$current" \
    "$SKIP_ORDINARY_REMAINING" "$CURRENT_ARTIFACT/work/unresolved_tasks.json" \
    "$LANE_INDEX" "$LANE_COUNT" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); phase=sys.argv[2]; current=sys.argv[3]; skip=sys.argv[4]=="1"
unresolved=json.load(open(sys.argv[5])); lane_index=int(sys.argv[6]); lane_count=int(sys.argv[7])
if isinstance(unresolved,dict):
    unresolved=unresolved.get("tasks") or unresolved.get("instance_ids") or unresolved.get("unresolved") or []
lane_tasks={task for index,task in enumerate(unresolved) if index % lane_count == lane_index}
if phase=="ordinary":
    keys=() if skip else ("pending","retryable_ordinary")
else:
    keys=("ground_truth_eligible","pending","retryable_ground_truth","retryable_ordinary") if skip else ("ground_truth_eligible","retryable_ground_truth")
for key in keys:
    for task in s.get(key) or []:
        if task != current and task in lane_tasks:
            print(task)
            raise SystemExit
PY
}

restore_case_image() {
  local task_id="$1" record image tag prefix select
  refresh_docker || return 1
  record="$RECORD_ROOT/$task_id.digest"
  [[ -s "$record" ]] || return 1
  image="$(awk 'NR==1 {print $2}' "$record")"
  [[ "$image" == ghcr.io/openhands/eval-agent-server:* ]] || return 1
  if docker image inspect "$image" >/dev/null 2>&1; then
    return 0
  fi
  tag="${image#*:}"
  prefix="${tag%%-sweb.eval.x86_64.*}"
  [[ -n "$prefix" && "$prefix" != "$tag" ]] || return 1
  select="$CURRENT_ARTIFACT/work/current_image_select${LANE_SUFFIX}.txt"
  printf '%s\n' "$task_id" > "$select.tmp.$$"
  mv -f "$select.tmp.$$" "$select"
  env ROOT="$REPO_ROOT" IMAGE_TAG_PREFIX="$prefix" RESTORE_MANAGE_LOCKS=1 \
    "$PERSIST" restore "$select" 1 >> "$LOG" 2>&1 || return 1
  docker image inspect "$image" >/dev/null 2>&1
}

prefetch_case_image() {
  local task_id="$1" record image tag prefix select rc=0
  refresh_docker || return 1
  record="$RECORD_ROOT/$task_id.digest"
  [[ -s "$record" ]] || return 1
  image="$(awk 'NR==1 {print $2}' "$record")"
  [[ "$image" == ghcr.io/openhands/eval-agent-server:* ]] || return 1
  if docker image inspect "$image" >/dev/null 2>&1; then
    return 0
  fi
  tag="${image#*:}"
  prefix="${tag%%-sweb.eval.x86_64.*}"
  [[ -n "$prefix" && "$prefix" != "$tag" ]] || return 1
  select="$CURRENT_ARTIFACT/work/prefetch_image_select.$BASHPID.txt"
  printf '%s\n' "$task_id" > "$select"
  printf '[%s] prefetch start task=%s\n' "$(date -Is)" "$task_id" >> "$LOG"
  env ROOT="$REPO_ROOT" IMAGE_TAG_PREFIX="$prefix" RESTORE_MANAGE_LOCKS=1 \
    "$PERSIST" restore "$select" 1 >> "$LOG" 2>&1 || rc=$?
  rm -f "$select"
  if (( rc == 0 )) && docker image inspect "$image" >/dev/null 2>&1; then
    printf '[%s] prefetch complete task=%s\n' "$(date -Is)" "$task_id" >> "$LOG"
    return 0
  fi
  printf '[%s] prefetch deferred task=%s rc=%s (foreground restore will retry)\n' \
    "$(date -Is)" "$task_id" "$rc" >> "$LOG"
  return 1
}

prune_case_image() {
  local task_id="$1" record image tag prefix select cache_root path
  refresh_docker || return 0
  record="$RECORD_ROOT/$task_id.digest"
  [[ -s "$record" ]] || return 0
  image="$(awk 'NR==1 {print $2}' "$record")"
  tag="${image#*:}"
  prefix="${tag%%-sweb.eval.x86_64.*}"
  select="$CURRENT_ARTIFACT/work/current_image_select${LANE_SUFFIX}.txt"
  printf '%s\n' "$task_id" > "$select.tmp.$$"
  mv -f "$select.tmp.$$" "$select"
  env ROOT="$REPO_ROOT" IMAGE_TAG_PREFIX="$prefix" "$PERSIST" prune "$select" 1 >> "$LOG" 2>&1 || true
  cache_root=/root/.cache/mica/swebench_repos
  for path in "$cache_root"/image_"$task_id"_*; do
    [[ -d "$path" && "$path" == "$cache_root"/image_"$task_id"_* ]] || continue
    rm -rf -- "$path"
  done
}

run_one_case() {
  local task_id="$1" phase="$2" model_path="$3" precision="$4"
  local one_json="$CURRENT_ARTIFACT/work/current_task${LANE_SUFFIX}.json"
  local attempt_file="$CURRENT_ARTIFACT/work/attempts/$phase/$task_id.count"
  local attempts=0 rc=0 prefetch_pid="" prefetch_task=""
  mkdir -p "$(dirname "$attempt_file")" "$CURRENT_ARTIFACT/work/results" \
    "$CURRENT_ARTIFACT/work/rewind" "$CURRENT_ARTIFACT/work/phase_logs"
  [[ -s "$attempt_file" ]] && attempts="$(cat "$attempt_file")"
  attempts="$((attempts + 1))"
  (( attempts <= MAX_CASE_ATTEMPTS )) || \
    block "$CURRENT_MODEL $phase exceeded $MAX_CASE_ATTEMPTS attempts for $task_id"
  printf '%s\n' "$attempts" > "$attempt_file.tmp"
  mv -f "$attempt_file.tmp" "$attempt_file"
  python3 - "$one_json" "$task_id" <<'PY'
import json,os,sys
p=sys.argv[1]; t=p+".tmp"
open(t,"w").write(json.dumps([sys.argv[2]],indent=2)+"\n")
os.replace(t,p)
PY
  CURRENT_TASK="$task_id"
  CURRENT_PHASE="${phase}_restore"
  write_status running "restoring audited OCI case image; attempt=$attempts"
  until restore_case_image "$task_id"; do
    CURRENT_PHASE="${phase}_waiting_for_dind_or_image"
    write_status retrying "OCI restore failed for $task_id; retry in ${RETRY_SECONDS}s"
    sleep "$RETRY_SECONDS"
  done
  if [[ "$PREFETCH_NEXT_IMAGE" == 1 ]]; then
    update_training_state || true
    prefetch_task="$(next_task_after_current "$phase" "$task_id")"
    if [[ -n "$prefetch_task" ]]; then
      prefetch_case_image "$prefetch_task" 9>&- &
      prefetch_pid=$!
      printf '[%s] overlapped OCI prefetch pid=%s current=%s next=%s\n' \
        "$(date -Is)" "$prefetch_pid" "$task_id" "$prefetch_task" >> "$LOG"
    fi
  fi
  CURRENT_PHASE="${phase}_training"
  write_status running "max_iterations=500; locator=multi_candidate_mi; attempt=$attempts; prefetch_next=${prefetch_task:-none}"
  local -a command
  command=(
    "$TRAIN_PYTHON" "$RUNNER"
    --config "$CURRENT_CONFIG"
    --traj-dir "$CURRENT_ARTIFACT/work/failed_trajectories"
    --skills-dir "$CURRENT_ARTIFACT/skills"
    --memory-dir "$CURRENT_ARTIFACT/memory"
    --library ""
    --locator multi_candidate_mi
    --training-mode
    --max-rounds 3
    --act-max-iterations 500
    --swebench-only
    --task-file "$one_json"
    --task-metadata "$DATASET_JSON"
    --training-ids "$CURRENT_ARTIFACT/work/train_ids.txt"
    --forbidden-test-ids "$CURRENT_ARTIFACT/work/test_ids.txt"
    --ground-truth-field patch
    --ground-truth-source swebench_reference_solution_patch_train_only
    --validation-protocol official_instance_image_v1
    --output-dir "$CURRENT_ARTIFACT/work/results"
    --rewind-output-dir "$CURRENT_ARTIFACT/work/rewind"
    --resume-results "$CURRENT_ARTIFACT/work/results/results.jsonl"
    --exp-tag "$CURRENT_MODEL-skills-train150"
  )
  if [[ "$phase" == ground_truth ]]; then
    command+=(--ground-truth-assisted-training-retry)
    [[ "$SKIP_ORDINARY_REMAINING" == 1 ]] && \
      command+=(--ground-truth-direct-training)
  fi
  refresh_docker || rc=1
  if (( rc == 0 )); then
    env \
      HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
      MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 \
      MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1 \
      MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
      MICA_PARALLEL_MI_PROBES=1 \
      MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
      MICA_AGENT_OCI_RECORD_ROOT="$RECORD_ROOT" \
      MICA_VLLM_HOOK_PATH="$REPO_ROOT/third_party/vLLM-Hook" \
      MICA_PHASE_LOG_DIR="$CURRENT_ARTIFACT/work/phase_logs" \
      MICA_SERVING_PRECISION="$precision" MICA_SERVING_TP_SIZE=1 \
      MICA_ACT_PHYSICAL_GPUS="$ACT_GPU" LD_LIBRARY_PATH="$CONDA_LIB" \
      "${command[@]}" >> "$LOG" 2>&1 9>&- || rc=$?
  fi
  if [[ -n "$prefetch_pid" ]]; then
    wait "$prefetch_pid" || true
  fi
  prune_case_image "$task_id"
  CURRENT_TASK=""
  update_training_state || true
  if (( rc != 0 )); then
    write_status retrying "$phase runner exited rc=$rc for $task_id"
  fi
}

run_phase() {
  local phase="$1" model_path="$2" precision="$3" task
  while true; do
    update_training_state || true
    task="$(next_task "$phase")"
    [[ -n "$task" ]] || return 0
    run_one_case "$task" "$phase" "$model_path" "$precision"
  done
}

run_ground_truth_phase() {
  local model_path="$1" precision="$2" lane1_pid lane1_rc=0
  if [[ "$PARALLEL_GT_LANES" == 1 || "$WORKER_ONLY" == 1 ]]; then
    run_phase ground_truth "$model_path" "$precision"
    return
  fi
  # Both lanes share the already validated model stack, but own disjoint case
  # shards, task files, status files and logs. The parent alone freezes skills.
  (
    trap - EXIT
    trap 'exit 130' TERM INT
    LANE_WORKER_CHILD=1
    LANE_INDEX=1
    LANE_COUNT=2
    LANE_SUFFIX=.lane1
    STATUS="$ROOT/lane1.status"
    LOG="$ROOT/lane1.log"
    PREFETCH_NEXT_IMAGE=0
    CURRENT_PHASE=ground_truth_training
    write_status running "parallel GT lane 1/2 started"
    run_phase ground_truth "$model_path" "$precision"
    CURRENT_TASK=""
    CURRENT_PHASE=lane_complete
    write_status complete "parallel GT lane 1/2 exhausted its deterministic shard"
  ) &
  lane1_pid=$!
  LANE_INDEX=0
  LANE_COUNT=2
  LANE_SUFFIX=.lane0
  PREFETCH_NEXT_IMAGE=0
  CURRENT_PHASE=ground_truth_training
  write_status running "parallel GT lane 0/2 started; lane1_pid=$lane1_pid"
  run_phase ground_truth "$model_path" "$precision"
  wait "$lane1_pid" || lane1_rc=$?
  LANE_INDEX=0
  LANE_COUNT=1
  LANE_SUFFIX=""
  (( lane1_rc == 0 )) || block "$CURRENT_MODEL GT lane 1/2 failed rc=$lane1_rc"
  update_training_state || block "$CURRENT_MODEL parallel GT state refresh failed"
  CURRENT_PHASE=ground_truth_complete
  write_status running "both disjoint GT lanes complete; entering common audit/freeze"
}

train_model() {
  local model_key="$1" model_path="$2" official_model="$3"
  local tool_parser="$4" reasoning_parser="$5" precision="$6"
  local resume_complete=0
  CURRENT_MODEL="$model_key"
  CURRENT_ARTIFACT="$ARTIFACT_BASE/$model_key/swe_lite"
  CURRENT_PHASE="preparing_frozen_train150"
  CURRENT_TASK=""
  mkdir -p "$CURRENT_ARTIFACT/work"
  if [[ "$SKIP_PREPARE_EXISTING" == 1 ]]; then
    for required in \
      "$CURRENT_ARTIFACT/preparation_manifest.json" \
      "$CURRENT_ARTIFACT/work/unresolved_tasks.json" \
      "$CURRENT_ARTIFACT/work/train_ids.txt" \
      "$CURRENT_ARTIFACT/work/test_ids.txt"; do
      [[ -s "$required" ]] || block "existing prepared artifact is incomplete: $required"
    done
    update_training_state || true
    python3 - "$CURRENT_ARTIFACT/work/training_state.json" \
      "$CURRENT_ARTIFACT/work/unresolved_tasks.json" \
      "$CURRENT_ARTIFACT/work/train_ids.txt" "$CURRENT_ARTIFACT/work/test_ids.txt" \
      "$CURRENT_ARTIFACT/preparation_manifest.json" \
      "$CURRENT_ARTIFACT/work/source_evidence.json" "$model_key" <<'PY'
import hashlib,json,sys
state=json.load(open(sys.argv[1])); unresolved=json.load(open(sys.argv[2]))
train={line.strip() for line in open(sys.argv[3]) if line.strip()}
test={line.strip() for line in open(sys.argv[4]) if line.strip()}
manifest=json.load(open(sys.argv[5]))
assert isinstance(unresolved,list) and len(unresolved)>0
assert len(set(unresolved))==len(unresolved) and set(unresolved).issubset(train)
assert not (train & test)
assert state.get("requested")==len(unresolved)
assert state.get("recorded",0) <= len(unresolved)
assert manifest.get("model_key")==sys.argv[7]
assert manifest.get("unresolved")==len(unresolved)
assert manifest.get("train_test_overlap")==0
assert manifest.get("source_evidence_sha256")==hashlib.sha256(open(sys.argv[6],"rb").read()).hexdigest()
PY
    [[ $? -eq 0 ]] || block "$model_key existing prepared ledger failed integrity checks"
    write_status running \
      "adopting existing prepared artifact; lane=${LANE_INDEX}/${LANE_COUNT}; no source re-export"
  elif [[ -s "$CURRENT_ARTIFACT/work/training_state.json" && \
        -s "$CURRENT_ARTIFACT/preparation_manifest.json" ]] && \
     python3 - "$CURRENT_ARTIFACT/work/training_state.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s.get("complete") is True
assert s.get("requested") == 111 and s.get("recorded") == 111
assert not any(s.get(k) for k in (
    "pending", "retryable_ordinary", "retryable_ground_truth", "ground_truth_eligible"
))
PY
  then
    resume_complete=1
    write_status running \
      "adopting complete durable training ledger; skipping non-idempotent source re-export"
    printf '[%s] RESUME_COMPLETE_LEDGER model=%s requested=111 recorded=111\n' \
      "$(date -Is)" "$model_key" >> "$LOG"
  else
    write_status running "exporting exact official-eval source trajectories"
    python3 "$MANAGER" prepare \
      --artifact-root "$CURRENT_ARTIFACT" --model-key "$model_key" \
      --model-path "$model_path" --official-model "$official_model" \
      --train-ids "$TRAIN_IDS" --test-ids "$TEST_IDS" \
      --dataset-json "$DATASET_JSON" --official-root "$OFFICIAL_ROOT" \
      --terminal-history-root "$TERMINAL_HISTORY_ROOT" \
      >> "$LOG" 2>&1 || block "$model_key trajectory preparation failed"
    update_training_state || true
  fi
  start_model_stack "$model_key" "$model_path" "$tool_parser" "$reasoning_parser"
  render_config "$model_path"
  if [[ "$SKIP_ORDINARY_REMAINING" == 1 ]]; then
    CURRENT_PHASE="ordinary_skipped_to_ground_truth"
    write_status running \
      "user cutover: retain recorded ordinary rows; route every remaining case directly to GT-assisted recovery"
    printf '[%s] PROTOCOL_CUTOVER skip_ordinary_remaining=1 recorded=%s pending=%s gt_eligible=%s\n' \
      "$(date -Is)" "$(json_count recorded)" "$(json_count pending)" \
      "$(json_count ground_truth_eligible)" >> "$LOG"
  else
    run_phase ordinary "$model_path" "$precision"
  fi
  run_ground_truth_phase "$model_path" "$precision"
  if [[ "$WORKER_ONLY" == 1 ]]; then
    update_training_state || true
    CURRENT_PHASE="lane_complete"
    write_status complete \
      "GT worker lane ${LANE_INDEX}/${LANE_COUNT} exhausted its deterministic shard"
    stop_current_stack
    CURRENT_SERVICES=""
    return 0
  fi
  update_training_state || block "$model_key has incomplete results after both passes"
  CURRENT_PHASE="backfilling_analysis_skill_transactions"
  write_status running "replaying any missing train-only skill transactions from verified recoveries"
  "$TRAIN_PYTHON" "$SKILL_TRANSACTION_BACKFILL" \
    --artifact-root "$CURRENT_ARTIFACT" \
    --config "$CURRENT_CONFIG" \
    --minimum-analysis-skills 3 \
    >> "$LOG" 2>&1 || block "$model_key analysis-skill transaction backfill failed"
  CURRENT_PHASE="freezing_artifact"
  write_status running "strict memory/skills provenance audit"
  python3 "$MANAGER" finalize \
    --artifact-root "$CURRENT_ARTIFACT" --quarantine-root "$QUARANTINE_ROOT" \
    >> "$LOG" 2>&1 || block "$model_key strict artifact freeze failed"
  CURRENT_PHASE="model_complete"
  write_status running "$model_key skills artifact frozen"
  stop_current_stack
  CURRENT_SERVICES=""
}

test -x "$MANAGER" -a -x "$RUNNER" -a -x "$PERSIST" -a -x "$HOOK_SERVER" -a \
  -x "$SKILL_TRANSACTION_BACKFILL" || \
  block "required training scripts are missing or non-executable"
test -x "$TRAIN_PYTHON" -a -x "$VLLM_VENV/bin/vllm" || \
  block "required Python/vLLM environments are missing"
test "$(sha256sum "$TRAIN_IDS" | awk '{print $1}')" = \
  8fafd69b0ee540d442d912580870e895c79e3496bb5a68aeafc15e9b1c56b5cc || \
  block "frozen Lite train150 hash mismatch"
test "$(sha256sum "$TEST_IDS" | awk '{print $1}')" = \
  3b24c2d079c9b6b9dec90637ec73d8499d7fa239a6c313a65342a62a81c61faa || \
  block "frozen Lite test150 hash mismatch"

write_status waiting_for_official_eval "durable post-eval chain installed"
if [[ "$SKIP_OFFICIAL_GATE" == 1 ]]; then
  [[ "$SKIP_PREPARE_EXISTING" == 1 && "$MODEL_SEQUENCE" == qwen35_9b && \
     -s "$ARTIFACT_BASE/qwen35_9b/swe_lite/preparation_manifest.json" ]] || \
    block "SKIP_OFFICIAL_GATE is permitted only for pre-audited Qwen9B train-only artifacts"
else
  wait_for_official_eval
fi
if [[ "$SKIP_OFFICIAL_GATE" != 1 ]]; then
  stop_obsolete_baseline_services
fi

for scheduled_model in $MODEL_SEQUENCE; do
  case "$scheduled_model" in
    gptoss20b)
      train_model gptoss20b /root/data/gpt-oss-20b gptoss20b-act-baseline-final \
        openai openai_gptoss mxfp4
      ;;
    qwen35_4b)
      train_model qwen35_4b /root/data/models/Qwen3.5-4B qwen35-4b-act-baseline-final \
        qwen3_coder qwen3 bfloat16
      ;;
    qwen35_9b)
      train_model qwen35_9b /root/data/models/Qwen3.5-9B qwen35-9b-act-baseline-final \
        qwen3_coder qwen3 bfloat16
      ;;
    *)
      block "unsupported MODEL_SEQUENCE entry: $scheduled_model"
      ;;
  esac
done

if [[ "$WORKER_ONLY" == 1 ]]; then
  CURRENT_MODEL=""
  CURRENT_ARTIFACT=""
  CURRENT_PHASE="lane_complete"
  write_status complete \
    "GT worker lane ${LANE_INDEX}/${LANE_COUNT} completed; coordinator owns final audit/freeze"
  cleanup
  exit 0
fi

CURRENT_MODEL=""
CURRENT_ARTIFACT=""
CURRENT_PHASE="complete"
write_status complete "requested Lite train150 skills artifacts are frozen; models=$MODEL_SEQUENCE"
python3 -S "$RESULTS_UPDATER" >> "$LOG" 2>&1 || true
cleanup
exit 0
