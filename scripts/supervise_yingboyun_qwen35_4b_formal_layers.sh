#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/formal_layers}"
TRAIN_ROOT="${TRAIN_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b}"
TRAINED="$TRAIN_ROOT/swe_lite"
QWEN_COMPARISON="${QWEN_COMPARISON:-/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b}"
MODEL="${MODEL:-/root/data/models/Qwen3.5-4B}"
MODEL_KEY="${MODEL_KEY:-qwen35_4b}"
DATASET_JSON="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
TEST_IDS="$CODE/data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt"
TEST_UNRESOLVED="$QWEN_COMPARISON/frozen/test_unresolved.json"
TEST_TRAJECTORIES="${TEST_TRAJECTORIES:-$QWEN_COMPARISON/frozen/trajectories}"
TRAIN_IDS="$TRAINED/work/train_ids.txt"
TRAIN_UNRESOLVED="$TRAINED/work/unresolved_tasks.json"
TRAIN_TRAJECTORIES="$TRAINED/work/failed_trajectories"
TRAIN_RECOVERY_DIR="$TRAINED/work/results"
TRAIN_RECOVERY_RESULTS="$TRAIN_RECOVERY_DIR/results.jsonl"
RUNNER="$CODE/scripts/run_ca_rewind_loop.py"
ONLINE_RUNNER="$CODE/scripts/run_formal_mica_online_swe_20260826.py"
EXPORTER="$CODE/scripts/export_latest_rewind_predictions.py"
EVALUATOR="$CODE/scripts/run_yingboyun_comparison_official_eval.py"
BUILDKIT_WORKER="$CODE/scripts/run_yingboyun_lite_buildkit_case.py"
PERSIST="$CODE/scripts/persist_swebench_lite_agent_images.sh"
META_GENERATOR="$CODE/scripts/run_meta_harness_generator.py"
EXTRACT_CALIBRATION="$CODE/scripts/extract_l2_entropy_calibration_observations.py"
CALIBRATE="$CODE/scripts/calibrate_l2_entropy_threshold.py"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"
IMAGE_MANIFEST="$CODE/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT="/root/data/swebench_lite_official_images"
RECORD_ROOT="$IMAGE_ROOT/.agent_prebuild_oci/records"
PY="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
VLLM_VENV="/root/data/mica_runtime/venvs/vllm-server"
CONDA_LIB="/root/data/mica_runtime/conda/mica-py312/lib"
HOOK_SERVER="$CODE/scripts/hookllm_server.py"
FORWARDER="$CODE/integrations/swebench_eval_scripts/tcp_forwarder.py"
SERVICES="$ROOT/runtime/services"
CONFIG="${CONFIG:-$ROOT/runtime/qwen35-4b-swe-lite-formal.yaml}"
STATUS="$ROOT/supervisor.status"
LOG="$ROOT/supervisor.log"
PID_FILE="$ROOT/supervisor.pid"
LOCK_FILE="$ROOT/supervisor.lock"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-20}"
RETRY_SECONDS="${RETRY_SECONDS:-60}"
SERVICES_ONLY="${SERVICES_ONLY:-0}"
ACT_MAX_NUM_SEQS="${ACT_MAX_NUM_SEQS:-2}"
ACT_MAX_MODEL_LEN="${ACT_MAX_MODEL_LEN:-131072}"
DUAL_ACT_LAYOUT="${DUAL_ACT_LAYOUT:-0}"
FOUR_GPU_LAYOUT="${FOUR_GPU_LAYOUT:-0}"
TWO_GPU_SPLIT_LAYOUT="${TWO_GPU_SPLIT_LAYOUT:-0}"
ACT_GPU="${ACT_GPU:-0}"
if [[ "$FOUR_GPU_LAYOUT" == 1 ]]; then
  ACT_GPU_MEMORY_UTILIZATION="${ACT_GPU_MEMORY_UTILIZATION:-0.40}"
  ATTENTION_GPU="${ATTENTION_GPU:-0}"
  HIDDEN_GPU="${HIDDEN_GPU:-2}"
  AUX_GPU="${AUX_GPU:-3}"
  HOOK_GPU_MEMORY_UTILIZATION="${HOOK_GPU_MEMORY_UTILIZATION:-0.85}"
  ANALYSIS_BASE_URL="http://127.0.0.1:8003/v1"
elif [[ "$TWO_GPU_SPLIT_LAYOUT" == 1 ]]; then
  ACT_GPU_MEMORY_UTILIZATION="${ACT_GPU_MEMORY_UTILIZATION:-0.85}"
  ATTENTION_GPU="${ATTENTION_GPU:-1}"
  HIDDEN_GPU="${HIDDEN_GPU:-1}"
  AUX_GPU=""
  HOOK_GPU_MEMORY_UTILIZATION="${HOOK_GPU_MEMORY_UTILIZATION:-0.42}"
  ANALYSIS_BASE_URL="http://127.0.0.1:8000/v1"
else
  ACT_GPU_MEMORY_UTILIZATION="${ACT_GPU_MEMORY_UTILIZATION:-0.40}"
  ATTENTION_GPU="${ATTENTION_GPU:-0}"
  HIDDEN_GPU="${HIDDEN_GPU:-0}"
  AUX_GPU=""
  HOOK_GPU_MEMORY_UTILIZATION="${HOOK_GPU_MEMORY_UTILIZATION:-0.27}"
  ANALYSIS_BASE_URL="http://127.0.0.1:8000/v1"
fi
CURRENT_PHASE="starting"
CURRENT_TASK=""

mkdir -p "$ROOT/runtime" "$SERVICES"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\nmodel=%s\nphase=%s\ntask=%s\nnote=%s\nlog=%s\n' \
    "$(date -Is)" "$state" "$$" "$MODEL_KEY" "$CURRENT_PHASE" "$CURRENT_TASK" "$note" "$LOG" >"$tmp"
  mv -f "$tmp" "$STATUS"
}

pid_alive() { [[ "${1:-}" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null; }

stop_managed_pid() {
  local file="$1" expected="$2" pid cmd pgid
  pid="$(cat "$file" 2>/dev/null || true)"
  pid_alive "$pid" || { rm -f "$file"; return 0; }
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *"$expected"* ]] || {
    printf '[%s] refusing to stop unexpected pid=%s cmd=%s\n' "$(date -Is)" "$pid" "$cmd" >>"$LOG"
    return 1
  }
  pgid="$(ps -p "$pid" -o pgid= | tr -d ' ')"
  if [[ "$pgid" == "$pid" ]]; then
    kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi
  for _ in $(seq 1 30); do pid_alive "$pid" || break; sleep 2; done
  pid_alive "$pid" && kill -KILL "$pid" 2>/dev/null || true
  rm -f "$file"
}

stop_stack() {
  stop_managed_pid "$SERVICES/forwarder.pid" tcp_forwarder.py || true
  stop_managed_pid "$SERVICES/act.pid" 'vllm serve' || true
  stop_managed_pid "$SERVICES/act_gpu1.pid" 'vllm serve' || true
  stop_managed_pid "$SERVICES/analysis.pid" 'vllm serve' || true
  stop_managed_pid "$SERVICES/attention.pid" hookllm_server.py || true
  stop_managed_pid "$SERVICES/hidden_states.pid" hookllm_server.py || true
}

cleanup() { stop_stack; rm -f "$PID_FILE"; }
trap 'CURRENT_PHASE=stopped; write_status stopped "termination requested"; cleanup; exit 0' TERM INT
trap 'rm -f "$PID_FILE"' EXIT

block() {
  CURRENT_PHASE=blocked
  write_status blocked "$1"
  printf '[%s] BLOCKED %s\n' "$(date -Is)" "$1" >>"$LOG"
  python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
  cleanup
  exit 1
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

verify_model_identity() {
  local port="$1"
  curl --noproxy '*' -fsS --max-time 10 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:${port}/v1/models" | python3 -c \
    'import json,sys; d=json.load(sys.stdin); expected=sys.argv[1]; assert {x["id"] for x in d["data"]}=={expected}' \
    "$MODEL"
}

start_stack() {
  stop_stack
  local -a ports=(8000 8011 8012 18000)
  [[ "$FOUR_GPU_LAYOUT" == 1 ]] && ports+=(8003)
  [[ "$DUAL_ACT_LAYOUT" == 1 ]] && ports+=(8020)
  for port in "${ports[@]}"; do
    ss -ltn "sport = :$port" | tail -n +2 | grep -q . && block "required port $port is occupied"
  done
  CURRENT_PHASE=starting_act_service
  write_status running "starting Qwen3.5-4B Act endpoint on GPU${ACT_GPU}"
  nohup setsid env CUDA_VISIBLE_DEVICES="$ACT_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LD_LIBRARY_PATH="$CONDA_LIB" PATH="$VLLM_VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/vllm" serve "$MODEL" --enable-auto-tool-choice \
      --tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only \
      --enable-prefix-caching --mamba-cache-mode align \
      --host 127.0.0.1 --port 8000 --api-key token-mica \
      --max-model-len "$ACT_MAX_MODEL_LEN" --served-model-name "$MODEL" \
      --gpu-memory-utilization "$ACT_GPU_MEMORY_UTILIZATION" \
      --max-num-seqs "$ACT_MAX_NUM_SEQS" --seed 20260727 \
      >>"$SERVICES/act.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$SERVICES/act.pid"
  wait_http http://127.0.0.1:8000/health "$SERVICES/act.pid" __HTTP_200__ || block "Qwen3.5-4B Act endpoint failed"
  verify_model_identity 8000 || block "Qwen3.5-4B Act endpoint identity mismatch"

  if [[ "$FOUR_GPU_LAYOUT" == 1 ]]; then
    CURRENT_PHASE=starting_analysis_service
    write_status running "starting same-model CA/locator/judge endpoint on GPU${AUX_GPU}"
    nohup setsid env CUDA_VISIBLE_DEVICES="$AUX_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      LD_LIBRARY_PATH="$CONDA_LIB" PATH="$VLLM_VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
      "$VLLM_VENV/bin/vllm" serve "$MODEL" --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only \
        --enable-prefix-caching --mamba-cache-mode align \
        --host 127.0.0.1 --port 8003 --api-key token-mica \
        --max-model-len "$ACT_MAX_MODEL_LEN" --served-model-name "$MODEL" \
        --gpu-memory-utilization "$ACT_GPU_MEMORY_UTILIZATION" --max-num-seqs 1 --seed 20260727 \
        >>"$SERVICES/analysis.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$SERVICES/analysis.pid"
    wait_http http://127.0.0.1:8003/health "$SERVICES/analysis.pid" __HTTP_200__ || block "Qwen3.5-4B analysis endpoint failed"
    verify_model_identity 8003 || block "Qwen3.5-4B analysis endpoint identity mismatch"
  fi

  CURRENT_PHASE=starting_attention_hook
  write_status running "starting direct attention hook on GPU${ATTENTION_GPU}"
  nohup setsid env CUDA_VISIBLE_DEVICES="$ATTENTION_GPU" PYTHONNOUSERSITE=1 VLLM_USE_V1=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$CODE/third_party/vLLM-Hook/vllm_hook_plugins" LD_LIBRARY_PATH="$CONDA_LIB" \
    PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/python" "$HOOK_SERVER" --mode attention --port 8011 \
      --model-path "$MODEL" --attention-config auto --gpu-memory-utilization "$HOOK_GPU_MEMORY_UTILIZATION" \
      --max-model-len 8192 >>"$SERVICES/attention.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$SERVICES/attention.pid"
  wait_http http://127.0.0.1:8011/health "$SERVICES/attention.pid" '"probe": "attention"' || block "attention hook failed"

  CURRENT_PHASE=starting_hidden_state_hook
  write_status running "starting direct hidden-state hook on GPU${HIDDEN_GPU}"
  nohup setsid env CUDA_VISIBLE_DEVICES="$HIDDEN_GPU" PYTHONNOUSERSITE=1 VLLM_USE_V1=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$CODE/third_party/vLLM-Hook/vllm_hook_plugins" LD_LIBRARY_PATH="$CONDA_LIB" \
    PATH="$VLLM_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM_VENV/bin/python" "$HOOK_SERVER" --mode hidden_states --port 8012 \
      --model-path "$MODEL" --hidden-layers 8,16,24 --gpu-memory-utilization "$HOOK_GPU_MEMORY_UTILIZATION" \
      --max-model-len 8192 >>"$SERVICES/hidden_states.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$SERVICES/hidden_states.pid"
  wait_http http://127.0.0.1:8012/health "$SERVICES/hidden_states.pid" '"probe": "hidden_state"' || block "hidden-state hook failed"

  python3 - "$MODEL" <<'PY'
import json,os,sys,urllib.request
expected=os.path.realpath(sys.argv[1])
for port,probe in ((8011,"attention"),(8012,"hidden_state")):
    health=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=10))
    assert health["service"]=="mica-real-mi-hook"
    assert health["evidence"]=="direct_model_internal"
    assert health["probe"]==probe and os.path.realpath(health["model"])==expected
    assert health["probe_config_sha256"] and health["probe_layers"]
PY
  [[ $? -eq 0 ]] || block "formal HookLLM health provenance mismatch"
  curl --noproxy '*' -fsS --max-time 240 -H 'Content-Type: application/json' \
    --data '{"prompt":"Task: fix code. Tool: tests failed.","goal_text":"fix code","last_tool_text":"tests failed"}' \
    http://127.0.0.1:8011/probe | python3 -c \
    'import json,math,sys; d=json.load(sys.stdin); assert d.get("_source")=="direct_attention_hook"; assert all(math.isfinite(float(d[k])) for k in ("attention_to_goal","attention_to_last_tool"))' \
    || block "formal direct attention probe smoke test failed"
  curl --noproxy '*' -fsS --max-time 240 -H 'Content-Type: application/json' \
    --data '{"prompt":"Task: fix code. Tool: tests failed.","layers":[8,16,24]}' \
    http://127.0.0.1:8012/probe | python3 -c \
    'import json,math,sys; d=json.load(sys.stdin); assert d.get("_source")=="direct_hidden_state_hook"; n=d.get("layer_norms") or {}; assert n and all(math.isfinite(float(v)) for v in n.values())' \
    || block "formal direct hidden-state probe smoke test failed"

  if [[ "$DUAL_ACT_LAYOUT" == 1 ]]; then
    CURRENT_PHASE=starting_gpu1_act
    write_status running "starting GPU1 Qwen Act replica for two disjoint case lanes"
    nohup setsid env CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      LD_LIBRARY_PATH="$CONDA_LIB" PATH="$VLLM_VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
      "$VLLM_VENV/bin/vllm" serve "$MODEL" --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only \
        --enable-prefix-caching --mamba-cache-mode align \
        --host 127.0.0.1 --port 8020 --api-key token-mica \
        --max-model-len "$ACT_MAX_MODEL_LEN" --served-model-name "$MODEL" \
        --gpu-memory-utilization 0.42 --max-num-seqs "$ACT_MAX_NUM_SEQS" --seed 20260727 \
        >>"$SERVICES/act_gpu1.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$SERVICES/act_gpu1.pid"
    wait_http http://127.0.0.1:8020/health "$SERVICES/act_gpu1.pid" __HTTP_200__ || block "GPU1 Qwen Act failed capacity/readiness checks"
    verify_model_identity 8020 || block "GPU1 Qwen Act model identity mismatch"
  fi

  nohup setsid python3 "$FORWARDER" --listen-host 0.0.0.0 --listen-port 18000 \
    --target-host 127.0.0.1 --target-port 8000 >>"$SERVICES/forwarder.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$SERVICES/forwarder.pid"
  wait_http http://127.0.0.1:18000/health "$SERVICES/forwarder.pid" __HTTP_200__ || block "container model forwarder failed"

  MICA_RUNTIME_ROOT="$ROOT/runtime" MICA_LLM_MODEL="openai/$MODEL" \
    MICA_LLM_BASE_URL=http://127.0.0.1:8000/v1 MICA_LLM_API_KEY=token-mica \
    MICA_CRITICAL_LLM_BASE_URL="$ANALYSIS_BASE_URL" \
    MICA_ERROR_LOCATOR_BASE_URL="$ANALYSIS_BASE_URL" \
    MICA_JUDGE_LLM_BASE_URL="$ANALYSIS_BASE_URL" \
    MICA_ATTN_HOOK_SERVER_URL=http://127.0.0.1:8011 \
    MICA_HS_HOOK_SERVER_URL=http://127.0.0.1:8012 \
    python3 "$CODE/scripts/repro/render_mica_config.py" --dataset swe_lite --output "$CONFIG" \
    >>"$LOG" 2>&1 || block "formal config rendering failed"
}

refresh_docker() {
  local socket
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || return 1
  export DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45
  timeout 8 docker info >/dev/null 2>&1
}

restore_case_image() {
  local task="$1" record image tag prefix select="$ROOT/runtime/current-image.txt"
  refresh_docker || return 1
  record="$RECORD_ROOT/$task.digest"
  [[ -s "$record" ]] || return 1
  image="$(awk 'NR==1 {print $2}' "$record")"
  [[ "$image" == ghcr.io/openhands/eval-agent-server:* ]] || return 1
  docker image inspect "$image" >/dev/null 2>&1 && return 0
  tag="${image#*:}"; prefix="${tag%%-sweb.eval.x86_64.*}"
  printf '%s\n' "$task" >"$select.tmp" && mv -f "$select.tmp" "$select"
  env ROOT="$CODE" IMAGE_TAG_PREFIX="$prefix" RESTORE_MANAGE_LOCKS=1 "$PERSIST" restore "$select" 1 >>"$LOG" 2>&1 || return 1
  docker image inspect "$image" >/dev/null 2>&1
}

prune_case_image() {
  local task="$1" record image tag prefix select="$ROOT/runtime/current-image.txt"
  refresh_docker || return 0
  record="$RECORD_ROOT/$task.digest"; [[ -s "$record" ]] || return 0
  image="$(awk 'NR==1 {print $2}' "$record")"; tag="${image#*:}"; prefix="${tag%%-sweb.eval.x86_64.*}"
  printf '%s\n' "$task" >"$select.tmp" && mv -f "$select.tmp" "$select"
  env ROOT="$CODE" IMAGE_TAG_PREFIX="$prefix" "$PERSIST" prune "$select" 1 >>"$LOG" 2>&1 || true
  local cache_root=/root/.cache/mica/swebench_repos path
  for path in "$cache_root"/image_"$task"_*; do
    [[ -d "$path" && "$path" == "$cache_root"/image_"$task"_* ]] || continue
    rm -rf -- "$path"
  done
}

recovery_valid() {
  python3 -S - "$1" "$2" <<'PY' >/dev/null 2>&1
import json,sys
path,task=sys.argv[1:]
latest=None
try:
 for line in open(path,errors="replace"):
  try: row=json.loads(line)
  except json.JSONDecodeError: continue
  if row.get("task_id")==task: latest=row
except OSError: pass
assert latest is not None
assert not latest.get("ca_analysis_failed")
assert str(latest.get("final_failure_reason") or "").lower() != "infrastructure"
assert latest.get("validation_protocol") == "official_instance_image_v1"
assert not any(str(r.get("reflection_reason") or "").lower()=="infrastructure" for r in latest.get("rounds") or [])
PY
}

run_recovery_set() {
  local phase="$1" ids="$2" trajectories="$3" output="$4"
  local one="$ROOT/runtime/current-task.json" task attempts rc
  mkdir -p "$output" "$output/rewind" "$output/attempts"
  while read -r task; do
    [[ -n "$task" ]] || continue
    recovery_valid "$output/results.jsonl" "$task" && continue
    attempts="$(cat "$output/attempts/$task.count" 2>/dev/null || echo 0)"
    while ! recovery_valid "$output/results.jsonl" "$task"; do
      attempts=$((attempts+1)); (( attempts <= MAX_ATTEMPTS )) || block "$phase exceeded $MAX_ATTEMPTS attempts for $task"
      printf '%s\n' "$attempts" >"$output/attempts/$task.count"
      printf '["%s"]\n' "$task" >"$one.tmp" && mv -f "$one.tmp" "$one"
      CURRENT_PHASE="${phase}_restore"; CURRENT_TASK="$task"
      write_status running "restoring audited OCI image; attempt=$attempts"
      until restore_case_image "$task"; do sleep "$RETRY_SECONDS"; done
      CURRENT_PHASE="$phase"; write_status running "formal_l1 max_iterations=500 max_rounds=3"
      rc=0
      env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
        MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_AGENT_OCI_RECORD_ROOT="$RECORD_ROOT" \
        MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1 \
        MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
        MICA_PARALLEL_MI_PROBES=1 \
        MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
        MICA_VLLM_HOOK_PATH="$CODE/third_party/vLLM-Hook" MICA_SERVING_PRECISION=bfloat16 \
        MICA_SERVING_TP_SIZE=1 MICA_ACT_PHYSICAL_GPUS="$ACT_GPU" LD_LIBRARY_PATH="$CONDA_LIB" \
        "$PY" "$RUNNER" --config "$CONFIG" --traj-dir "$trajectories" \
          --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
          --locator multi_candidate_mi --method-contract formal_l1 \
          --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
          --max-rounds 3 --act-max-iterations 500 --swebench-only --task-file "$one" \
          --task-metadata "$DATASET_JSON" --validation-protocol official_instance_image_v1 \
          --output-dir "$output" --rewind-output-dir "$output/rewind" \
          --resume-results "$output/results.jsonl" --exp-tag "qwen35-4b-$phase" \
          >>"$output/run.log" 2>&1 || rc=$?
      prune_case_image "$task"
      (( rc == 0 )) || sleep "$RETRY_SECONDS"
    done
  done < <(python3 -S - "$ids" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); text=p.read_text()
try: values=json.loads(text)
except json.JSONDecodeError: values=[x.strip() for x in text.splitlines() if x.strip()]
for value in values: print(value)
PY
  )
  CURRENT_TASK=""
}

freeze_support_artifacts() {
  local train_formal="$TRAIN_RECOVERY_DIR" train_results="$TRAIN_RECOVERY_RESULTS"
  local status="$TRAINED/l1_experience/official_status.jsonl"
  [[ -f "$TRAINED/.skills_training_complete" ]] && return 0
  CURRENT_PHASE=freezing_formal_support_artifacts
  write_status running "deriving L2/L3 support from completed audited train recovery; no train rerun"
  mkdir -p "$TRAINED/l1_experience" "$TRAINED/l2_calibration"
  python3 -S - "$train_results" "$TRAIN_UNRESOLVED" "$status" <<'PY'
import json,os,sys
results,ids_path,out=sys.argv[1:]
ids=json.load(open(ids_path)); latest={}
for line in open(results,errors="replace"):
 try:r=json.loads(line)
 except json.JSONDecodeError:continue
 if r.get("task_id") in ids: latest[r["task_id"]]=r
assert set(latest)==set(ids)
rows=[]
for task in ids:
 r=latest[task]
 assert not r.get("ca_analysis_failed")
 assert str(r.get("final_failure_reason") or "").lower()!="infrastructure"
 assert r.get("validation_protocol")=="official_instance_image_v1"
 rows.append({"instance_id":task,"status":"resolved" if r.get("final_success") else "unresolved"})
tmp=out+f".tmp.{os.getpid()}"
open(tmp,"w").write("".join(json.dumps(x,sort_keys=True)+"\n" for x in rows)); os.replace(tmp,out)
PY
  [[ $? -eq 0 ]] || block "formal train L1 status freeze failed"
  "$PY" "$META_GENERATOR" --result-dirs "$train_formal" --source-method formal_l1 \
    --official-status "$status" --train-ids "$TRAIN_IDS" --source-benchmark swebench_lite \
    --config "$CONFIG" --llm-role critical_agent \
    --output "$TRAINED/l1_experience/library.json" \
    --manifest-output "$TRAINED/l1_experience/frozen_manifest.json" \
    --min-cluster-size 2 --min-repos 1 --cross-domain-check >>"$LOG" 2>&1 || \
    block "formal train-only L1 experience distillation failed"
  "$PY" "$EXTRACT_CALIBRATION" --results "$train_results" \
    --train-ids "$TRAIN_IDS" --output "$TRAINED/l2_calibration/observations.jsonl" \
    >>"$LOG" 2>&1 || block "formal L2 calibration observation extraction failed"
  "$PY" "$CALIBRATE" --observations "$TRAINED/l2_calibration/observations.jsonl" \
    --train-ids "$TRAIN_IDS" --output "$TRAINED/l2_calibration/frozen_entropy_threshold.json" \
    >>"$LOG" 2>&1 || block "formal L2 threshold calibration failed"
  python3 -S - "$TRAINED/l1_experience/library.json" \
    "$TRAINED/l1_experience/frozen_manifest.json" <<'PY'
import json,sys
library=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
skills=library.get("skills") or []
assert skills, "formal L3 experience library is empty"
assert manifest.get("frozen") is True
assert int(manifest.get("experience_count") or 0)==len(skills)
assert int(manifest.get("official_resolved_source_count") or 0)>0
PY
  [[ $? -eq 0 ]] || block "formal L3 frozen experience gate failed"
  touch "$TRAINED/.skills_training_complete"
}

online_valid() {
  python3 -S - "$1" "$2" <<'PY' >/dev/null 2>&1
import json,sys
latest=None
try:
 for line in open(sys.argv[1],errors="replace"):
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r.get("task_id")==sys.argv[2]: latest=r
except OSError:pass
assert latest and latest.get("generation_complete") is True
PY
}

run_online_set() {
  local method="$1" model_name="$2" output="$3" task attempts rc pod_ip
  local one="$ROOT/runtime/current-online-task.json"
  mkdir -p "$output/attempts"
  pod_ip="$(hostname -I | awk '{print $1}')"
  [[ -n "$pod_ip" ]] || block "cannot determine container-reachable pod IP"
  while read -r task; do
    [[ -n "$task" ]] || continue
    online_valid "$output/results.jsonl" "$task" && continue
    attempts="$(cat "$output/attempts/$task.count" 2>/dev/null || echo 0)"
    while ! online_valid "$output/results.jsonl" "$task"; do
      attempts=$((attempts+1)); (( attempts <= MAX_ATTEMPTS )) || block "$method exceeded $MAX_ATTEMPTS attempts for $task"
      printf '%s\n' "$attempts" >"$output/attempts/$task.count"
      printf '["%s"]\n' "$task" >"$one.tmp" && mv -f "$one.tmp" "$one"
      CURRENT_PHASE="${method}_restore"; CURRENT_TASK="$task"; write_status running "restoring audited OCI image"
      until restore_case_image "$task"; do sleep "$RETRY_SECONDS"; done
      CURRENT_PHASE="$method"; write_status running "max_iterations=500; frozen train-only artifacts"
      refresh_docker || { sleep "$RETRY_SECONDS"; continue; }
      rc=0
      env MICA_TRAIN_ROOT="$TRAIN_ROOT" MICA_AGENT_OCI_RECORD_ROOT="$RECORD_ROOT" \
        MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 \
        MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1 \
        MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
        MICA_PARALLEL_MI_PROBES=1 \
        MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
        MICA_AUDITED_DOCKER_HOSTS="$DOCKER_HOST" \
        MICA_CONTAINER_MODEL_FORWARDERS="8000=http://$pod_ip:18000/v1" \
        HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
        "$PY" "$ONLINE_RUNNER" --method "$method" --dataset swe_lite \
          --config "$CONFIG" --select "$one" --tasks "$DATASET_JSON" \
          --output-dir "$output" --model-name "$model_name" >>"$output/run.log" 2>&1 || rc=$?
      prune_case_image "$task"
      (( rc == 0 )) || sleep "$RETRY_SECONDS"
    done
  done <"$TEST_IDS"
  CURRENT_TASK=""
}

run_official_eval() {
  local name="$1" select="$2" predictions="$3" output="$4"; shift 4
  local -a model_args=(); local model
  for model in "$@"; do model_args+=(--model "$model"); done
  mkdir -p "$output"
  while [[ ! -e "$output/OFFICIAL_TERMINAL" ]]; do
    refresh_docker || { sleep "$RETRY_SECONDS"; continue; }
    CURRENT_PHASE="${name}_official_eval"; write_status running "official TestSpec/grading"
    "$PY" "$EVALUATOR" --master-select "$select" --predictions-root "$predictions" \
      --output-root "$output" --image-manifest "$IMAGE_MANIFEST" --image-root "$IMAGE_ROOT" \
      --dataset-json "$DATASET_JSON" --python "$PY" --docker-host "$DOCKER_HOST" \
      --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" --workers 2 \
      --timeout 1800 --max-eval-attempts 3 --retry-seconds "$RETRY_SECONDS" \
      "${model_args[@]}" >>"$output/supervisor.log" 2>&1
    [[ -e "$output/OFFICIAL_TERMINAL" ]] || sleep "$RETRY_SECONDS"
  done
  [[ -e "$output/OFFICIAL_COMPLETE" ]] || block "$name official eval ended with eval_error"
  python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
}

for required in "$TRAINED/frozen_manifest.json" "$TRAINED/ARTIFACT_AUDIT.json" \
  "$TRAIN_IDS" "$TRAIN_UNRESOLVED" "$TRAIN_TRAJECTORIES" "$TEST_IDS" \
  "$TRAIN_RECOVERY_RESULTS" "$TEST_UNRESOLVED" "$TEST_TRAJECTORIES" \
  "$DATASET_JSON" "$IMAGE_MANIFEST"; do
  [[ -e "$required" ]] || block "required artifact missing: $required"
done
"$PY" "$CODE/scripts/repro/skills_gate.py" --dataset swe_lite \
  --manifest "$TRAINED/frozen_manifest.json" >>"$LOG" 2>&1 || \
  block "frozen Qwen3.5-4B train-only skills gate failed"

start_stack

if [[ "$SERVICES_ONLY" == 1 ]]; then
  CURRENT_PHASE=services_ready
  CURRENT_TASK=""
  write_status running \
    "Qwen3.5-4B shared Act/locator/CA service and real MI hooks ready; max_num_seqs=$ACT_MAX_NUM_SEQS"
  while true; do
    if ! pid_alive "$(cat "$SERVICES/act.pid" 2>/dev/null || true)" \
       || ! pid_alive "$(cat "$SERVICES/attention.pid" 2>/dev/null || true)" \
       || ! pid_alive "$(cat "$SERVICES/hidden_states.pid" 2>/dev/null || true)" \
       || ! curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null 2>&1 \
       || ! curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8011/health >/dev/null 2>&1 \
       || ! curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8012/health >/dev/null 2>&1; then
      printf '[%s] service health check failed; rebuilding the managed stack\n' \
        "$(date -Is)" >>"$LOG"
      start_stack
    fi
    if [[ "$DUAL_ACT_LAYOUT" == 1 ]] && ! curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8020/health >/dev/null 2>&1; then
      printf '[%s] GPU1 Qwen Act health failed; rebuilding managed stack\n' "$(date -Is)" >>"$LOG"
      start_stack
    fi
    CURRENT_PHASE=services_ready
    write_status running \
      "Qwen3.5-4B service watchdog healthy; waiting for/serving new MICA workers"
    sleep 60
  done
fi

freeze_support_artifacts
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true

CURRENT_PHASE=formal_l1
run_recovery_set formal_l1 "$TEST_UNRESOLVED" "$TEST_TRAJECTORIES" "$ROOT/formal_l1/generation"
L1_MODEL=qwen35-4b-formal-l1-test75
L1_PRED="$ROOT/formal_l1/official_eval/predictions/$L1_MODEL"
mkdir -p "$L1_PRED"
"$PY" "$EXPORTER" --results "$ROOT/formal_l1/generation/results.jsonl" \
  --task-ids "$TEST_UNRESOLVED" --output "$L1_PRED/predictions.jsonl" \
  --manifest "$L1_PRED/provenance.jsonl" --model-name "$L1_MODEL" >>"$LOG" 2>&1 || \
  block "formal L1 prediction export failed"
run_official_eval formal_l1 "$TEST_UNRESOLVED" "$ROOT/formal_l1/official_eval/predictions" \
  "$ROOT/formal_l1/official_eval/evaluation" "$L1_MODEL"

ONLINE_PRED="$ROOT/formal_online/predictions"
L2_MODEL=qwen35-4b-formal-l2-test150
L3_MODEL=qwen35-4b-formal-l3-test150
run_online_set formal_l2 "$L2_MODEL" "$ONLINE_PRED/$L2_MODEL"
run_online_set formal_l3 "$L3_MODEL" "$ONLINE_PRED/$L3_MODEL"
run_official_eval formal_online "$TEST_IDS" "$ONLINE_PRED" \
  "$ROOT/formal_online/official_eval/evaluation" "$L2_MODEL" "$L3_MODEL"

CURRENT_PHASE=complete; CURRENT_TASK=""
write_status complete "Qwen3.5-4B skills-derived formal L1/L2/L3 and official evaluations complete"
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
cleanup
exit 0
