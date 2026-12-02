#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
QWEN9_OUT="/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
HYBRID2036="$PROJECT/data/splits/hybridgym_issuelocalize_30repos/all_cases_30repos.txt"
MICA_REPAIR_MARKER="$PROJECT/.runtime/mica_repair_in_progress"
SKILLS_OUT="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
export DOCKER_HOST="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"
export XDG_RUNTIME_DIR="${MICA_DATASET_XDG_RUNTIME_DIR:-/tmp/xdg-run-1016-datasets}"
export OPENHANDS_DOCKER_START_LOCK="/tmp/openhands-docker-start.lock"
export OPENHANDS_HEALTH_REQUEST_TIMEOUT="5"
export XDG_CACHE_HOME="/new_disk1/jiayue_pu_data/user_cache/xdg"
export HF_HOME="/new_disk1/jiayue_pu_data/user_cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python-bytecode"
mkdir -p "$QUEUE/logs"
log="$QUEUE/logs/supervisor.log"

log_line() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"
}

ensure_dataset_docker() {
  if timeout 5s docker info >/dev/null 2>&1; then
    return 0
  fi
  if ! pgrep -af 'dockerd-rootless.sh.*docker_datasets/docker-data' >/dev/null; then
    nohup setsid "$PROJECT/scripts/start_dataset_docker_rootless_20260813.sh" \
      >>"$QUEUE/logs/dataset_docker_launcher.log" 2>&1 </dev/null &
    log_line "restarted new-disk rootless Docker pid=$!"
  fi
  local attempt
  for attempt in $(seq 1 90); do
    timeout 5s docker info >/dev/null 2>&1 && return 0
    sleep 2
  done
  log_line "new-disk rootless Docker did not become ready"
  return 1
}

cleanup_stale_experiment_containers() {
  local now created age container name
  now=$(date +%s)
  while read -r container name; do
    [[ -n "$container" ]] || continue
    case "$name" in
      agent-server-*|sweb.eval.*) ;;
      *) continue ;;
    esac
    created=$(docker inspect -f '{{.Created}}' "$container" 2>/dev/null) || continue
    created=$(date -d "$created" +%s 2>/dev/null) || continue
    age=$((now - created))
    if (( age >= 1800 )); then
      if docker rm "$container" >/dev/null 2>&1; then
        log_line "removed stale Created experiment container=$name age_s=$age"
      fi
    fi
  done < <(docker ps -a --filter status=created --format '{{.ID}} {{.Names}}' 2>/dev/null)
}

start_qwen36_lane() {
  local lane="$1"
  if pgrep -af "run_qwen36_core_lane_20260801.sh $lane" >/dev/null; then
    return
  fi
  nohup bash "$PROJECT/scripts/run_qwen36_core_lane_20260801.sh" "$lane" \
    >"$QUEUE/logs/qwen36_core_lane${lane}.launcher.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QUEUE/logs/qwen36_core_lane${lane}.pid"
  log_line "started Qwen3.6 core lane=$lane pid=$!"
}

start_qwen35_evaluator() {
  local short="$1" dataset="$2"
  if pgrep -af "incremental_eval_completed_cases.py.*generation-root $QWEN9_OUT/outputs/$short" \
      >/dev/null; then
    return
  fi
  nohup env \
    SWE_EVAL_DOCKER_HOST="$DOCKER_HOST" \
    SWE_EVAL_XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
    python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
      --dataset "$dataset" --split test --timeout 1800 --poll-seconds 60 \
      --generation-root "$QWEN9_OUT/outputs/$short" \
      --eval-root "$QWEN9_OUT/eval/${short}_official" \
      --select "$QUEUE/shards/qwen36_core/${short}.all.txt" \
      --run-id-prefix "qwen35_9b_${short}_binary_repair_20260810" \
      >>"$QWEN9_OUT/logs/${short}_official_eval.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QWEN9_OUT/logs/${short}_official_eval.pid"
  log_line "restarted Qwen3.5-9B evaluator=$short pid=$!"
}

start_qwen35_gaia_judge() {
  local output="$QWEN9_OUT/eval/gaia_judge/results.jsonl"
  if pgrep -f '[f]ollow_gaia_local_judge.py.*qwen35_9b_full_baseline_20260801/eval/gaia_judge' \
      >/dev/null; then
    return
  fi
  local input_glob="$QWEN9_OUT/outputs/gaia/**/*qwen35_9b_gaia*/output.jsonl"
  find "$QWEN9_OUT/outputs/gaia" -type d -name '*qwen35_9b_gaia*' \
    -print -quit 2>/dev/null | grep -q . || return
  mkdir -p "$(dirname "$output")"
  nohup env NO_PROXY="localhost,127.0.0.1" no_proxy="localhost,127.0.0.1" \
    python -u "$PROJECT/scripts/follow_gaia_local_judge.py" \
    --input-glob "$input_glob" --output "$output" \
    --base-url http://127.0.0.1:18010 --base-url http://127.0.0.1:18011 \
    --api-key token-mica --model Qwen3.5-9B --interval 60 \
    --workers 4 \
    --select "$QUEUE/shards/qwen36_core/gaia.all.txt" \
    >>"$QWEN9_OUT/logs/gaia_judge.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QWEN9_OUT/logs/gaia_judge.pid"
  log_line "restarted Qwen3.5-9B GAIA judge pid=$! dynamic_inputs=true"
}

start_qwen35_hybrid_evaluator() {
  [[ -f "$QUEUE/gate/verified_lite_gaia_all_models_methods_complete" ]] || return
  local eval_root="$QWEN9_OUT/eval/hybridgym_issuelocalize_30repos2036_official"
  if pgrep -af "incremental_hybridgym_issuelocalize_eval.py.*generation-root $QWEN9_OUT/outputs/hybridgym_issuelocalize" \
      >/dev/null; then
    return
  fi
  mkdir -p "$eval_root"
  nohup env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OPENHANDS_SUPPRESS_BANNER=1 NO_PROXY="localhost,127.0.0.1" \
    no_proxy="localhost,127.0.0.1" ionice -c3 nice -n 10 \
    "$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python" -u \
    "$PROJECT/scripts/incremental_hybridgym_issuelocalize_eval.py" \
    --generation-root "$QWEN9_OUT/outputs/hybridgym_issuelocalize" \
    --eval-root "$eval_root" --select "$HYBRID2036" --poll-seconds 60 \
    >>"$QWEN9_OUT/logs/hybrid_30repos2036_official_eval.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$QWEN9_OUT/logs/hybrid_30repos2036_official_eval.pid"
  log_line "restarted Qwen3.5-9B Hybrid-30repos2036 evaluator pid=$!"
}

start_qwen35_runtime() {
  start_qwen35_evaluator verified princeton-nlp/SWE-bench_Verified
  start_qwen35_evaluator lite princeton-nlp/SWE-bench_Lite
  # Two generation workers, one per remote A6000 service.  Additional worker
  # processes overloaded the shared Docker daemon and reduced effective GPU
  # throughput through repeated container health-check failures.
  if ! qwen35_three_dataset_baseline_ready; then
    for worker in 0 1; do
      # A one-pass marker is only a checkpoint, not completion evidence.  Keep
      # relaunching an idle worker: it rebuilds its select from final output rows
      # and official binary statuses, so completed cases are skipped while
      # infrastructure/generation failures return to the queue.
      if ! pgrep -af "run_qwen35_9b_baseline_worker_20260801.sh $worker" >/dev/null; then
        nohup bash "$PROJECT/scripts/run_qwen35_9b_baseline_worker_20260801.sh" "$worker" \
          >"$QWEN9_OUT/logs/worker${worker}.launcher.log" 2>&1 </dev/null &
        log_line "restarted Qwen3.5-9B worker=$worker pid=$!"
      fi
    done
    start_qwen35_gaia_judge
  fi
  start_qwen35_hybrid_evaluator
}

qwen35_three_dataset_baseline_ready() {
  jq -e '
    [.arms[] | select(
      .model == "qwen35_9b" and .method == "act_only" and
      (.dataset == "swe_verified" or .dataset == "swe_lite" or
       .dataset == "gaia_validation")
    )] | length == 3 and all(.complete)
  ' "$QUEUE/gate/verified_lite_gaia_fullset_audit.json" >/dev/null 2>&1
}

start_qwen35_method_arms() {
  qwen35_three_dataset_baseline_ready || return
  local root="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/qwen35_9b"
  local logs="$root/launcher_logs" method
  mkdir -p "$logs"
  for method in agenttracer llm_judge mica_l1 mica_l2; do
    [[ ! -f "$root/$method/.swe_complete" ]] || continue
    if pgrep -af "run_qwen36_fullset_feedback_arm_20260810.sh $method qwen35_9b" \
        >/dev/null; then
      continue
    fi
    nohup setsid bash "$PROJECT/scripts/run_qwen36_fullset_feedback_arm_20260810.sh" \
      "$method" qwen35_9b >>"$logs/${method}.log" 2>&1 </dev/null &
    log_line "started Qwen3.5 full-set arm=$method pid=$!"
  done

  if [[ -f "$SKILLS_OUT/frozen_manifest.json" \
        && -f "$root/mica_l1/.swe_complete" && -f "$root/mica_l2/.swe_complete" \
        && ! -f "$root/mica_l3/.swe_complete" ]] \
      && ! pgrep -af 'run_qwen36_fullset_feedback_arm_20260810.sh mica_l3 qwen35_9b' >/dev/null; then
    nohup setsid bash "$PROJECT/scripts/run_qwen36_fullset_feedback_arm_20260810.sh" \
      mica_l3 qwen35_9b >>"$logs/mica_l3.log" 2>&1 </dev/null &
    log_line "started deferred Qwen3.5 full-set arm=mica_l3 pid=$!"
  fi
  if [[ -f "$SKILLS_OUT/taxonomy/adaptive_taxonomy.json" \
        && -f "$root/agentracer/.swe_complete" && -f "$root/llm_judge/.swe_complete" \
        && ! -f "$root/adamast_inspired/.swe_complete" ]] \
      && ! pgrep -af 'run_qwen36_fullset_adamast_arm_20260811.sh qwen35_9b' >/dev/null; then
    nohup setsid bash "$PROJECT/scripts/run_qwen36_fullset_adamast_arm_20260811.sh" \
      qwen35_9b >>"$logs/adamast_inspired.log" 2>&1 </dev/null &
    log_line "started deferred Qwen3.5 full-set arm=adamast_inspired pid=$!"
  fi

  for method in agenttracer llm_judge adamast_inspired mica_l1 mica_l2 mica_l3; do
    [[ -f "$root/$method/.swe_complete" ]] || continue
    [[ ! -f "$root/$method/gaia_validation/.complete" ]] || continue
    if pgrep -af "run_qwen36_fullset_gaia_feedback_arm_20260811.sh $method qwen35_9b" \
        >/dev/null; then
      continue
    fi
    nohup setsid bash \
      "$PROJECT/scripts/run_qwen36_fullset_gaia_feedback_arm_20260811.sh" \
      "$method" qwen35_9b >>"$logs/${method}_gaia.log" 2>&1 </dev/null &
    log_line "started Qwen3.5 GAIA full-set arm=$method pid=$!"
  done
}

start_mica_skills_training() {
  if [[ -f "$SKILLS_OUT/frozen_manifest.json" ]] \
      && [[ -f "$SKILLS_OUT/taxonomy/adaptive_taxonomy.json" ]] \
      && jq -e '.recorded_cases == 299 and .infrastructure_retry_rows == 0 and
                 .validation_protocol == "official_instance_image_v1"' \
        "$SKILLS_OUT/frozen_manifest.json" >/dev/null 2>&1; then
    return
  fi
  if pgrep -af 'run_qwen36_swegym_skills_training_20260810.sh|run_ca_rewind_loop.py.*swegym_train_valid_failures_299' \
      >/dev/null; then
    return
  fi
  mkdir -p "$SKILLS_OUT/logs"
  nohup ionice -c3 nice -n 10 \
    bash "$PROJECT/scripts/run_qwen36_swegym_skills_training_20260810.sh" \
    >>"$SKILLS_OUT/logs/supervisor_launcher.log" 2>&1 </dev/null &
  log_line "restarted zero-leakage MICA skills training pid=$!"
}

start_qwen36_fullset_arms() {
  local method
  local launcher_root="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/qwen36_35b_a3b/launcher_logs"
  mkdir -p "$launcher_root"
  for method in agenttracer llm_judge mica_l1 mica_l2; do
    if [[ -f "/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/qwen36_35b_a3b/$method/.swe_complete" ]]; then
      continue
    fi
    if pgrep -af "run_qwen36_fullset_feedback_arm_20260810.sh $method" \
        >/dev/null; then
      continue
    fi
    nohup bash "$PROJECT/scripts/run_qwen36_fullset_feedback_arm_20260810.sh" "$method" \
      >>"$launcher_root/${method}.log" 2>&1 </dev/null &
    log_line "restarted Qwen3.6 full-set arm=$method pid=$!"
  done
}

start_qwen36_deferred_arms() {
  local root="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/qwen36_35b_a3b"
  local launcher_root="$root/launcher_logs"
  [[ -f "$SKILLS_OUT/frozen_manifest.json" ]] || return

  if [[ -f "$root/mica_l1/.swe_complete" && -f "$root/mica_l2/.swe_complete" \
        && ! -f "$root/mica_l3/.swe_complete" ]] \
      && ! pgrep -af 'run_qwen36_fullset_feedback_arm_20260810.sh mica_l3' >/dev/null; then
    nohup bash "$PROJECT/scripts/run_qwen36_fullset_feedback_arm_20260810.sh" mica_l3 \
      >>"$launcher_root/mica_l3.log" 2>&1 </dev/null &
    log_line "started deferred Qwen3.6 full-set arm=mica_l3 pid=$!"
  fi

  if [[ -f "$SKILLS_OUT/taxonomy/adaptive_taxonomy.json" \
        && -f "$root/agentracer/.swe_complete" \
        && -f "$root/llm_judge/.swe_complete" \
        && ! -f "$root/adamast_inspired/.swe_complete" ]] \
      && ! pgrep -af 'run_qwen36_fullset_adamast_arm_20260811.sh' >/dev/null; then
    nohup bash "$PROJECT/scripts/run_qwen36_fullset_adamast_arm_20260811.sh" \
      >>"$launcher_root/adamast_inspired.log" 2>&1 </dev/null &
    log_line "started deferred Qwen3.6 full-set arm=adamast_inspired pid=$!"
  fi
}

start_qwen36_gaia_arms() {
  local root="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/qwen36_35b_a3b"
  local launcher_root="$root/launcher_logs"
  local method
  for method in agenttracer llm_judge adamast_inspired mica_l1 mica_l2 mica_l3; do
    [[ -f "$root/$method/.swe_complete" ]] || continue
    [[ ! -f "$root/$method/gaia_validation/.complete" ]] || continue
    if pgrep -af "run_qwen36_fullset_gaia_feedback_arm_20260811.sh $method" \
        >/dev/null; then
      continue
    fi
    nohup setsid bash \
      "$PROJECT/scripts/run_qwen36_fullset_gaia_feedback_arm_20260811.sh" "$method" \
      >>"$launcher_root/${method}_gaia.log" 2>&1 </dev/null &
    log_line "started Qwen3.6 GAIA full-set feedback arm=$method pid=$!"
  done
}

start_post_gate() {
  # The legacy unresolved-only MICA matrix and Hybrid tail are intentionally
  # retired.  Formal method arms are owned by the 2026-08-10 full-set
  # launchers; this supervisor only maintains the Qwen3.5 baseline services.

  if [[ ! -f "$QUEUE/gate/qwen35_9b_started" ]] \
      && ! pgrep -af 'start_qwen35_9b_services_and_workers_20260801.sh' >/dev/null; then
    nohup bash "$PROJECT/scripts/start_qwen35_9b_services_and_workers_20260801.sh" \
      >"$QUEUE/logs/qwen35_9b_transition.launcher.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$QUEUE/logs/qwen35_9b_transition.pid"
    log_line "started Qwen3.5-9B transition pid=$!"
  fi

}

trap 'log_line "supervisor received stop signal"; exit 0' TERM INT
bash "$PROJECT/scripts/start_continuous_evaluators_20260801.sh" >>"$log" 2>&1 || true
log_line "continuous experiment supervisor started"

while true; do
  ensure_dataset_docker || { sleep 60; continue; }
  cleanup_stale_experiment_containers
  # Idempotent watchdog: restores Lite, Verified and Hybrid evaluators if any
  # of them exited between supervisor iterations.
  SKIP_QUEUE_REFRESH=1 bash "$PROJECT/scripts/start_continuous_evaluators_20260801.sh" \
    >>"$log" 2>&1 || true
  # Formal full-set arms are independent of the legacy queue snapshot.  Keep
  # them alive even if inventory refresh is temporarily blocked by storage or
  # another evaluator failure.
  start_qwen36_fullset_arms
  start_qwen36_deferred_arms
  start_qwen36_gaia_arms
  start_qwen35_method_arms
  python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" \
    >>"$log" 2>&1 || { log_line "queue refresh failed"; sleep 60; continue; }
  # Recompute the only gate that may release Hybrid.  A non-zero exit merely
  # means some of the 42 full-set arms remain incomplete.
  python "$PROJECT/scripts/update_three_dataset_fullset_gate_20260810.py" \
    >>"$log" 2>&1 || true
  start_mica_skills_training
  # Once Qwen3.5 has started, its evaluators and one-pass completion markers
  # remain supervised even if a later Qwen3.6 eval_error re-closes the old
  # binary gate.  A historical gate regression must not strand active work.
  if [[ -f "$QUEUE/gate/qwen35_9b_started" ]]; then
    start_qwen35_runtime
  fi
  if grep -qx ready "$QUEUE/gate/qwen36_core_binary_ready"; then
    start_post_gate
  elif [[ ! -f "$QUEUE/gate/qwen35_9b_started" ]]; then
    start_qwen36_lane 0
    start_qwen36_lane 1
    start_qwen36_lane 2
  fi
  sleep 300
done
