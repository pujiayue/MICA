#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b
SOCK=/var/ebcloud/ed05e508-50f0-410a-b38d-673ec8173635/dind/docker.sock
LAUNCHER="$CODE/scripts/run_yingboyun_qwen35_4b_comparison_arms.sh"
EVAL_SUPERVISOR="$CODE/scripts/supervise_yingboyun_qwen35_4b_comparison_official_eval.sh"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
VLLM=/root/data/mica_runtime/venvs/vllm-server
CONDA=/root/data/mica_runtime/conda/mica-py312
MODEL=/root/data/models/Qwen3.5-4B
INTERVAL=${MICA_WATCH_INTERVAL:-30}
STALE_SECONDS=${MICA_RUNNER_STALE_SECONDS:-300}
ACTIVE_CHILD_MAX_SECONDS=${MICA_ACTIVE_CHILD_MAX_SECONDS:-1800}
VALIDATION_CHILD_MAX_SECONDS=${MICA_VALIDATION_CHILD_MAX_SECONDS:-2400}
LOG="$BASE/runtime/watchdog.log"

mkdir -p "$BASE/runtime"
exec 8>"$BASE/runtime/watchdog.lock"
flock -n 8 || exit 0
printf '%s\n' "$$" >"$BASE/runtime/watchdog.pid"
trap 'rm -f "$BASE/runtime/watchdog.pid"' EXIT

log() { printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG"; }
health() { curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' "http://127.0.0.1:$1/v1/models" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); assert {x["id"] for x in d["data"]}=={sys.argv[1]}' "$MODEL" >/dev/null 2>&1; }

descendants_of() {
  local parent=$1 child
  while read -r child; do
    [[ -n "$child" ]] || continue
    descendants_of "$child"
    printf '%s\n' "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

process_age_seconds() {
  ps -o etimes= -p "$1" 2>/dev/null | tr -d ' '
}

command_age_limit() {
  local command=$1
  case "$command" in
    *"docker build"*|*"docker-buildx"*) printf '%s\n' "$VALIDATION_CHILD_MAX_SECONDS" ;;
    *) printf '%s\n' "$ACTIVE_CHILD_MAX_SECONDS" ;;
  esac
}

has_recent_active_command_descendant() {
  local parent=$1 child comm state age command limit
  while read -r child; do
    [[ -n "$child" ]] || continue
    comm=$(cat "/proc/$child/comm" 2>/dev/null || true)
    case "$comm" in bash|sh|dash|zsh) continue ;; esac
    state=$(awk '/^State:/{print $2}' "/proc/$child/status" 2>/dev/null || true)
    case "$state" in T|Z|X) continue ;; esac
    age=$(process_age_seconds "$child")
    [[ "$age" =~ ^[0-9]+$ ]] || continue
    command=$(tr '\0' ' ' <"/proc/$child/cmdline" 2>/dev/null || true)
    limit=$(command_age_limit "$command")
    (( age < limit )) && return 0
  done < <(descendants_of "$parent")
  return 1
}

repair_stale_command_descendants() {
  local parent=$1 arm=$2 child comm state age command cwd limit reason children
  local repaired=1
  while read -r child; do
    [[ -n "$child" && -d "/proc/$child" ]] || continue
    comm=$(cat "/proc/$child/comm" 2>/dev/null || true)
    case "$comm" in bash|sh|dash|zsh) continue ;; esac
    state=$(awk '/^State:/{print $2}' "/proc/$child/status" 2>/dev/null || true)
    [[ "$state" != Z && "$state" != X ]] || continue
    age=$(process_age_seconds "$child")
    [[ "$age" =~ ^[0-9]+$ ]] || continue
    command=$(tr '\0' ' ' <"/proc/$child/cmdline" 2>/dev/null || true)
    cwd=$(readlink "/proc/$child/cwd" 2>/dev/null || true)
    limit=$(command_age_limit "$command")
    reason=""
    if [[ "$state" == T && "$age" -ge "$STALE_SECONDS" ]]; then
      reason="stopped"
    elif [[ "$cwd" == *" (deleted)" && "$age" -ge "$STALE_SECONDS" ]]; then
      reason="deleted_cwd"
    elif (( age >= limit )); then
      reason="runtime_over_${limit}s"
    fi
    [[ -n "$reason" ]] || continue
    children=$(descendants_of "$child")
    [[ -z "$children" ]] || kill $children 2>/dev/null || true
    if [[ "$state" == T ]]; then
      kill -KILL "$child" 2>/dev/null || true
    else
      kill "$child" 2>/dev/null || true
    fi
    log "terminated stale child arm=$arm pid=$child state=$state age=${age}s reason=$reason command=${command:0:240}"
    repaired=0
  done < <(descendants_of "$parent")
  return "$repaired"
}

restart_stale_arm() {
  local arm=$1 idle_count=$2 dir="$BASE/arms/$1" pid_file pid age now descendants
  pid_file="$dir/formal-run.pid"
  [[ -s "$pid_file" && -f "$dir/formal-run.log" ]] || return 0
  pid=$(<"$pid_file")
  kill -0 "$pid" 2>/dev/null || return 0
  (( idle_count >= 6 )) || return 0
  now=$(date +%s)
  age=$((now - $(stat -c %Y "$dir/formal-run.log" 2>/dev/null || printf '%s' "$now")))
  (( age >= STALE_SECONDS )) || return 0
  if repair_stale_command_descendants "$pid" "$arm"; then
    log "$arm stale child repair issued; allowing runner one interval to recover"
    return 0
  fi
  if has_recent_active_command_descendant "$pid"; then
    log "$arm log stale ${age}s but an active child command remains; retaining runner"
    return 0
  fi
  log "restarting stale arm=$arm pid=$pid log_age=${age}s idle_samples=$idle_count"
  descendants=$(descendants_of "$pid")
  [[ -z "$descendants" ]] || kill $descendants 2>/dev/null || true
  kill "$pid" 2>/dev/null || true
  sleep 5
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
  [[ -z "$descendants" ]] || kill -KILL $descendants 2>/dev/null || true
  "$LAUNCHER" "$arm" 8>&- >>"$LOG" 2>&1 || log "stale restart failed arm=$arm"
}

start_vllm() {
  local gpu=$1 port=$2 dir="$BASE/runtime/services/gpu$1"
  mkdir -p "$dir"
  cd "$CODE" || return 1
  nohup setsid env CUDA_VISIBLE_DEVICES="$gpu" LD_LIBRARY_PATH="$CONDA/lib" \
    PATH="$VLLM/bin:$CONDA/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=localhost,127.0.0.1 \
    no_proxy=localhost,127.0.0.1 ALL_PROXY= all_proxy= HTTP_PROXY= http_proxy= HTTPS_PROXY= https_proxy= \
    "$VLLM/bin/vllm" serve "$MODEL" --enable-auto-tool-choice \
      --tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only \
      --host 127.0.0.1 --port "$port" --api-key token-mica \
      --max-model-len 131072 --served-model-name "$MODEL" \
      --gpu-memory-utilization 0.85 --max-num-seqs 1 --enable-prefix-caching \
      --seed 20260727 \
      >>"$dir/vllm.log" 2>&1 </dev/null 8>&- &
  printf '%s\n' "$!" >"$dir/vllm.pid"
  log "started vllm gpu=$gpu port=$port pid=$!"
}

taxonomy_frozen() {
  python3 - "$BASE/arms/adamast_inspired/training/adaptive_taxonomy.json" <<'PY' >/dev/null 2>&1
import json, sys
assert json.load(open(sys.argv[1]))["status"] == "frozen"
PY
}

start_taxonomy() {
  local dir="$BASE/arms/adamast_inspired/training" pid
  taxonomy_frozen && return 0
  pid=$(cat "$dir/taxonomy.pid" 2>/dev/null || true)
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && return 0
  mkdir -p "$dir"
  cd "$CODE" || return 1
  nohup env LITELLM_LOCAL_MODEL_COST_MAP=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY" experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py \
      --config scripts/qwen35_4b_comparison_gpu1.yaml \
      --traj-dir "$BASE/frozen/train_trajectories" \
      --train-ids "$BASE/frozen/train_unresolved.txt" \
      --forbidden-test-ids "$BASE/frozen/test150.txt" \
      --output "$dir/adaptive_taxonomy.json" --expected-traces 84 \
      --batch-size 5 --max-codes 12 --max-tokens 8192 \
      >>"$dir/taxonomy.log" 2>&1 </dev/null 8>&- &
  printf '%s\n' "$!" >"$dir/taxonomy.pid"
  log "started Qwen AdaMAST taxonomy induction pid=$! expected_traces=84"
}

generation_complete() {
  python3 - "$BASE" <<'PY' >/dev/null 2>&1
import json, sys
from pathlib import Path
b=Path(sys.argv[1]); ids=set(json.load(open(b/'frozen/test_unresolved.json')))
assert len(ids)==75
for arm in ('agenttracer_v2','llm_as_judge'):
 latest={}
 p=b/'arms'/arm/'generation/results.jsonl'
 for line in p.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except:continue
  if r.get('task_id') in ids:latest[r['task_id']]=r
 assert len(latest)==75
 for r in latest.values():
  assert str(r.get('final_failure_reason') or '').lower()!='infrastructure'
  assert not r.get('ca_analysis_failed')
p=b/'arms/adamast_inspired/generation/predictions.jsonl'
rows=[json.loads(x) for x in p.read_text(errors='replace').splitlines() if x.strip()]
assert {r.get('instance_id') for r in rows}==ids and len(rows)==75
assert not any(r.get('generation_error') for r in rows)
PY
}

last_dind_id=""; bad0=0; bad1=0; idle0=0; idle1=0
log "watchdog started pid=$$ interval=${INTERVAL}s stale=${STALE_SECONDS}s child_max=${ACTIVE_CHILD_MAX_SECONDS}s validation_child_max=${VALIDATION_CHILD_MAX_SECONDS}s"
while true; do
  current_dind_id=$(env DOCKER_HOST="unix://$SOCK" DOCKER_API_VERSION=1.45 docker info --format '{{.ID}}' 2>/dev/null || true)
  if [[ -n "$current_dind_id" && -n "$last_dind_id" && "$current_dind_id" != "$last_dind_id" ]]; then
    log "DinD changed old=$last_dind_id new=$current_dind_id; exact OCI restore remains enabled"
  fi
  [[ -n "$current_dind_id" ]] && last_dind_id=$current_dind_id

  if health 8010; then
    bad0=0
  elif ! pgrep -f 'vllm serve .*--port 8010' >/dev/null; then
    start_vllm 0 8010
    bad0=0
  else
    bad0=$((bad0+1))
  fi
  if health 8011; then
    bad1=0
  elif ! pgrep -f 'vllm serve .*--port 8011' >/dev/null; then
    start_vllm 1 8011
    bad1=0
  else
    bad1=$((bad1+1))
  fi
  if (( bad0 >= 6 )); then
    mapfile -t pids < <(pgrep -f 'vllm serve .*--port 8010' || true)
    ((${#pids[@]}==0)) || kill "${pids[@]}" 2>/dev/null || true
    sleep 10; start_vllm 0 8010; bad0=0
  fi
  if (( bad1 >= 6 )); then
    mapfile -t pids < <(pgrep -f 'vllm serve .*--port 8011' || true)
    ((${#pids[@]}==0)) || kill "${pids[@]}" 2>/dev/null || true
    sleep 10; start_vllm 1 8011; bad1=0
  fi

  if health 8010 && health 8011; then
    start_taxonomy || log "taxonomy launcher returned nonzero"
    "$LAUNCHER" all 8>&- >>"$LOG" 2>&1 || log "arm launcher returned nonzero"
  fi

  mapfile -t utils < <(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  if ((${#utils[@]}>=2)); then
    [[ ${utils[0]} == 0 ]] && idle0=$((idle0+1)) || idle0=0
    [[ ${utils[1]} == 0 ]] && idle1=$((idle1+1)) || idle1=0
    (( idle0 != 6 )) || log "gpu0 idle for about 3m; checking runner and service state"
    (( idle1 != 6 )) || log "gpu1 idle for about 3m; checking runner and service state"
    restart_stale_arm agenttracer_v2 "$idle0"
    restart_stale_arm llm_as_judge "$idle1"
    restart_stale_arm adamast_inspired "$idle1"
  fi

  if generation_complete && [[ -x "$EVAL_SUPERVISOR" ]]; then
    mkdir -p "$BASE/official_eval"
    eval_pid=$(cat "$BASE/official_eval/supervisor.pid" 2>/dev/null || true)
    if [[ ! "$eval_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$eval_pid" 2>/dev/null; then
      nohup "$EVAL_SUPERVISOR" >>"$BASE/official_eval/launcher.log" 2>&1 </dev/null 8>&- &
      log "generation complete; started official eval supervisor pid=$!"
    fi
  fi
  sleep "$INTERVAL"
done
