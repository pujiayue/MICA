#!/usr/bin/env bash
set -uo pipefail

# Complete the formal Qwen3.6 MICA matrix after the read-only CA fix. This
# queue preserves the frozen protocol (temperature 0.7, 3 rounds, 500 Act
# steps), retries only transient serving failures, then evaluates through the
# Docker daemon with maximal frozen-image coverage.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_corrected_zero_skills_20260808"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
VERIFIED_SKILLS="$QUEUE/../mica_qwen36_after_baseline_20260801/latest/training/verified_train50/skills"
LITE_LIBRARY="$PROJECT/data/skills_frozen/lite_train_frozen_20260724/library.json"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
LOGS="$OUT/logs"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$LOGS"

wait_api() {
  until curl --noproxy '*' -fsS --max-time 10 \
    -H 'Authorization: Bearer token-mica' \
    http://127.0.0.1:8010/v1/models | grep -q 'Qwen3.6-35B-A3B'; do
    sleep 15
  done
}

ledger_clean() {
  local result_file="$1" expected="$2"
  "$PY" - "$result_file" "$expected" <<'PY'
import json, pathlib, sys
path, expected = pathlib.Path(sys.argv[1]), int(sys.argv[2])
if not path.is_file():
    raise SystemExit(1)
rows = {}
for line in path.read_text(errors="replace").splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    rows[str(row.get("task_id"))] = row
transient = (
    "connection error", "connection refused", "connection reset", "timed out",
    "timeout", "service unavailable", "server disconnected", "502 bad gateway",
    "503 service unavailable", "504 gateway timeout",
)
bad = [row for row in rows.values() if row.get("ca_analysis_failed") and
       any(token in str(row.get("error") or "").lower() for token in transient)]
raise SystemExit(0 if len(rows) == expected and not bad else 1)
PY
}

run_arm_once() {
  local dataset="$1" method="$2" skills="$3" library="$4" tasks="$5" traj="$6"
  local arm="$OUT/arms/$dataset/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  "$PY" -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$traj" --task-file "$tasks" \
    --skills-dir "$skills" --memory-dir "$arm/memory" --library "$library" \
    --locator direct_llm_v2 --max-rounds 3 --act-max-iterations 500 \
    --swebench-only --freeze-skills \
    --exp-tag "${dataset}_${method}_readonly_fixed_20260809" \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --resume-results "$arm/generation/results.jsonl"
}

run_until_clean() {
  local dataset="$1" method="$2" skills="$3" library="$4" tasks="$5" traj="$6" expected="$7"
  local result_file="$OUT/arms/$dataset/$method/generation/results.jsonl"
  while ! ledger_clean "$result_file" "$expected"; do
    wait_api
    run_arm_once "$dataset" "$method" "$skills" "$library" "$tasks" "$traj" \
      >>"$LOGS/${dataset}_${method}_readonly_fixed_20260809.log" 2>&1 || true
    sleep 5
  done
}

# Do not race the targeted Verified repair already running on GPU 0/1.
while pgrep -f '[r]un_ca_rewind_loop.py.*arms/verified_mini' >/dev/null; do sleep 30; done

V_TASKS="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
V_TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
run_until_clean verified_mini mica_l2 "$ZERO" "$ZERO/library.json" "$V_TASKS" "$V_TRAJ" 24 & p2=$!
run_until_clean verified_mini mica_l3 "$VERIFIED_SKILLS" "$ZERO/library.json" "$V_TASKS" "$V_TRAJ" 24 & p3=$!
wait "$p2"; wait "$p3"

L_TASKS="$QUEUE/mica/latest/lite_test_unresolved.json"
L_TRAJ="$QUEUE/mica/latest/trajectories/lite_test_unresolved"
run_until_clean lite mica_l2 "$ZERO" "$ZERO/library.json" "$L_TASKS" "$L_TRAJ" 44 & p2=$!
run_until_clean lite mica_l3 "$ZERO" "$LITE_LIBRARY" "$L_TASKS" "$L_TRAJ" 44 & p3=$!
wait "$p2"; wait "$p3"

# Official evaluator: old daemon has Verified 24/24 and Lite 41/44 frozen
# instance images, versus only 17/24 and 11/44 on the datasets daemon.
export DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016"
for spec in \
  "verified_mini princeton-nlp/SWE-bench_Verified $V_TASKS" \
  "lite princeton-nlp/SWE-bench_Lite $L_TASKS"; do
  set -- $spec
  dataset="$1"; hf="$2"; tasks="$3"
  for method in mica_l1 mica_l2 mica_l3; do
    arm="$OUT/arms/$dataset/$method"
    "$PY" "$PROJECT/scripts/export_latest_rewind_predictions.py" \
      --results "$arm/generation/results.jsonl" --task-ids "$tasks" \
      --output "$arm/predictions.jsonl" --manifest "$arm/prediction_manifest.jsonl" \
      --model-name "qwen36-${dataset}-${method}-readonly-fixed"
    ionice -c3 nice -n 10 "$PY" "$PROJECT/scripts/run_latest_swebench_official_eval.py" \
      --dataset "$hf" --split test --predictions "$arm/predictions.jsonl" \
      --task-ids "$tasks" --run-id "qwen36_${dataset}_${method}_readonly_fixed_20260809" \
      --output-dir "$arm/official_eval" --workers 2 --timeout 1800 || true
  done
done
