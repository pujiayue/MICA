#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
SOCK=/var/ebcloud/ed05e508-50f0-410a-b38d-673ec8173635/dind/docker.sock
LAUNCHER="$CODE/scripts/run_yingboyun_gptoss_comparison_arms.sh"
SHARD_LAUNCHER="$CODE/scripts/run_yingboyun_agenttracer_shards.sh"
SHARD_ROOT="$BASE/arms/agenttracer_v2/parallel_2gpu_20260901"
INTERVAL=${MICA_WATCH_INTERVAL:-30}
STALE_SECONDS=${MICA_RUNNER_STALE_SECONDS:-900}
LOG="$BASE/runtime/watchdog.log"

mkdir -p "$BASE/runtime"
exec 8>"$BASE/runtime/watchdog-v2.lock"
flock -n 8 || exit 0
printf '%s\n' "$$" >"$BASE/runtime/watchdog.pid"

log() {
  printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG"
}

health() {
  curl -fsS --max-time 5 "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

descendants_of() {
  local parent=$1 child
  while read -r child; do
    [[ -n "$child" ]] || continue
    descendants_of "$child"
    printf '%s\n' "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

has_active_command_descendant() {
  local parent=$1 child comm
  while read -r child; do
    [[ -n "$child" ]] || continue
    comm=$(cat "/proc/$child/comm" 2>/dev/null || true)
    case "$comm" in
      bash|sh|dash|zsh) ;;
      *) return 0 ;;
    esac
  done < <(descendants_of "$parent")
  return 1
}

restart_stale_arm() {
  local arm=$1 idle_count=$2 dir pid_file pid age now descendants
  dir="$BASE/arms/$arm"
  pid_file="$dir/formal-run.pid"
  [[ -s "$pid_file" && -f "$dir/formal-run.log" ]] || return 0
  pid=$(<"$pid_file")
  kill -0 "$pid" 2>/dev/null || return 0
  (( idle_count >= 6 )) || return 0
  now=$(date +%s)
  age=$((now - $(stat -c %Y "$dir/formal-run.log" 2>/dev/null || printf '%s' "$now")))
  (( age >= STALE_SECONDS )) || return 0
  if has_active_command_descendant "$pid"; then
    log "$arm log stale ${age}s but an active child command remains; retaining runner"
    return 0
  fi
  log "restarting stale arm=$arm pid=$pid log_age=${age}s idle_samples=$idle_count"
  descendants=$(descendants_of "$pid")
  [[ -z "$descendants" ]] || kill $descendants 2>/dev/null || true
  kill "$pid" 2>/dev/null || true
  sleep 5
  if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
  [[ -z "$descendants" ]] || kill -KILL $descendants 2>/dev/null || true
  "$LAUNCHER" "$arm" 8>&- >>"$LOG" 2>&1 || log "stale restart failed arm=$arm"
}

restart_stale_shard() {
  local shard=$1 idle_count=$2 dir pid_file pid age now descendants
  [[ -f "$SHARD_ROOT/ENABLED" && ! -f "$SHARD_ROOT/COMPLETE" ]] || return 0
  dir="$SHARD_ROOT/$shard"
  pid_file="$dir/runner.pid"
  [[ -s "$pid_file" && -f "$dir/runner.log" ]] || return 0
  pid=$(<"$pid_file")
  kill -0 "$pid" 2>/dev/null || return 0
  (( idle_count >= 6 )) || return 0
  now=$(date +%s)
  age=$((now - $(stat -c %Y "$dir/runner.log" 2>/dev/null || printf '%s' "$now")))
  (( age >= STALE_SECONDS )) || return 0
  if has_active_command_descendant "$pid"; then
    log "$shard log stale ${age}s but an active child command remains; retaining shard"
    return 0
  fi
  log "restarting stale AgentTracer shard=$shard pid=$pid log_age=${age}s idle_samples=$idle_count"
  descendants=$(descendants_of "$pid")
  [[ -z "$descendants" ]] || kill $descendants 2>/dev/null || true
  kill "$pid" 2>/dev/null || true
  sleep 5
  if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
  [[ -z "$descendants" ]] || kill -KILL $descendants 2>/dev/null || true
  "$SHARD_LAUNCHER" 8>&- >>"$LOG" 2>&1 || log "stale shard restart failed shard=$shard"
}

start_vllm() {
  local gpu=$1 port=$2 dir venv conda
  dir="$BASE/runtime/services/gpu${gpu}"
  venv=/root/data/mica_runtime/venvs/vllm-server
  conda=/root/data/mica_runtime/conda/mica-py312
  mkdir -p "$dir"
  cd "$CODE" || return 1
  nohup env CUDA_VISIBLE_DEVICES="$gpu" \
    LD_LIBRARY_PATH="$conda/lib" \
    PATH="$venv/bin:$conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
    ALL_PROXY= all_proxy= HTTP_PROXY= http_proxy= HTTPS_PROXY= https_proxy= \
    "$venv/bin/vllm" serve /root/data/gpt-oss-20b \
      --enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss \
      --host 127.0.0.1 --port "$port" --api-key token-mica \
      --max-model-len 131072 --served-model-name /root/data/gpt-oss-20b \
      --gpu-memory-utilization 0.85 --max-num-seqs 1 --seed 20260727 \
      >>"$dir/vllm-watchdog.log" 2>&1 </dev/null 8>&- &
  log "restarted vllm gpu=$gpu port=$port pid=$!"
}

last_dind_id=""
bad0=0
bad1=0
idle0=0
idle1=0
log "watchdog started pid=$$ interval=${INTERVAL}s"

while true; do
  current_dind_id=$(env DOCKER_HOST="unix://$SOCK" DOCKER_API_VERSION=1.45 docker info --format '{{.ID}}' 2>/dev/null || true)
  if [[ -n "$current_dind_id" && -n "$last_dind_id" && "$current_dind_id" != "$last_dind_id" ]]; then
    log "DinD changed old=$last_dind_id new=$current_dind_id; runners will restore exact OCI images"
  fi
  [[ -n "$current_dind_id" ]] && last_dind_id=$current_dind_id

  if health 8010; then bad0=0; else bad0=$((bad0 + 1)); fi
  if health 8011; then bad1=0; else bad1=$((bad1 + 1)); fi

  if (( bad0 >= 6 )); then
    mapfile -t pids < <(pgrep -f 'vllm serve .*--port 8010' || true)
    if ((${#pids[@]})); then kill "${pids[@]}" 2>/dev/null || true; sleep 20; fi
    start_vllm 0 8010
    bad0=0
    sleep 30
  fi
  if (( bad1 >= 6 )); then
    mapfile -t pids < <(pgrep -f 'vllm serve .*--port 8011' || true)
    if ((${#pids[@]})); then kill "${pids[@]}" 2>/dev/null || true; sleep 20; fi
    start_vllm 1 8011
    bad1=0
    sleep 30
  fi

  if health 8010 && health 8011; then
    "$LAUNCHER" all 8>&- >>"$LOG" 2>&1 || log "launcher returned nonzero"
    if [[ -x "$SHARD_LAUNCHER" ]]; then
      "$SHARD_LAUNCHER" 8>&- >>"$LOG" 2>&1 || log "shard launcher returned nonzero"
    fi
  fi

  mapfile -t utils < <(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  if ((${#utils[@]} >= 2)); then
    if [[ ${utils[0]} == 0 ]]; then idle0=$((idle0 + 1)); else idle0=0; fi
    if [[ ${utils[1]} == 0 ]]; then idle1=$((idle1 + 1)); else idle1=0; fi
    if (( idle0 == 6 )); then log "gpu0 idle for about 3m; runner/service state retained for image restore or tool/test I/O"; fi
    if (( idle1 == 6 )); then log "gpu1 idle for about 3m; runner/service state retained for image restore or tool/test I/O"; fi
    restart_stale_arm agenttracer_v2 "$idle0"
    restart_stale_arm llm_as_judge "$idle1"
    restart_stale_arm adamast_inspired "$idle1"
    restart_stale_shard gpu0 "$idle0"
    restart_stale_shard gpu1 "$idle1"
  fi

  sleep "$INTERVAL"
done
