#!/usr/bin/env bash
set -uo pipefail

METHOD="${1:?agenttracer, llm_judge, adamast_inspired, mica_l1, mica_l2, or mica_l3}"
MODEL_KEY="${2:-qwen36_35b_a3b}"

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PY="$BENCH/.venv/bin/python"
PROTOCOL="$PROJECT/data/splits/fullset_method_protocol_20260810"
SELECT="$PROTOCOL/gaia_validation_full165.txt"
case "$MODEL_KEY:$METHOD" in
  qwen36_35b_a3b:agenttracer|qwen36_35b_a3b:llm_judge|qwen36_35b_a3b:adamast_inspired)
    SERVICE=8014; LLM_CONFIG=.llm_config/qwen36_fullset_gpu45.json
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8014_official_unresolved.yaml"
    ;;
  qwen36_35b_a3b:mica_l1|qwen36_35b_a3b:mica_l2|qwen36_35b_a3b:mica_l3)
    SERVICE=8010; LLM_CONFIG=.llm_config/qwen36_fullset_gpu01.json
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
    ;;
  qwen35_9b:agenttracer|qwen35_9b:mica_l1|qwen35_9b:mica_l3)
    SERVICE=18010; LLM_CONFIG=.llm_config/qwen35_9b_remote_gpu0.json
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen35_remote_gpu0.yaml"
    ;;
  qwen35_9b:llm_judge|qwen35_9b:adamast_inspired|qwen35_9b:mica_l2)
    SERVICE=18011; LLM_CONFIG=.llm_config/qwen35_9b_remote_gpu1.json
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen35_remote_gpu1.yaml"
    ;;
  *) exit 2 ;;
esac
OUT="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/$MODEL_KEY/$METHOD/gaia_validation"
if [[ "$MODEL_KEY" == qwen35_9b ]]; then
  RUN_TAG=qwen35; JUDGE_MODEL=Qwen3.5-9B
else
  RUN_TAG=qwen36; JUDGE_MODEL=Qwen3.6-35B-A3B
fi
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
TRAINED="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
TAXONOMY="$TRAINED/taxonomy/adaptive_taxonomy.json"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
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
export OPENHANDS_DOCKER_START_LOCK="/tmp/openhands-docker-start.lock"
export OPENHANDS_HEALTH_REQUEST_TIMEOUT="5"
export OPENHANDS_IMAGE_BUILD_LOCK="/tmp/openhands-image-build-old-daemon.lock"
export OPENHANDS_BUILDKIT_CACHE_MODE="off"
export OPENHANDS_SUPPRESS_BANNER=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export GAIA_DATASET_ROOT="/new_disk1/jiayue_pu_data/datasets/GAIA"
export GAIA_IMAGE_TARGET="binary-minimal"
export CONVERSATION_TIMEOUT="10800"
export TAVILY_API_KEY="${TAVILY_API_KEY}"
export GAIA_DISABLE_TAVILY_MCP="0"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$OUT/logs"

count_valid_generation() {
  "$PY" - "$1" "$2" <<'PY'
import json
import pathlib
import sys

root, selected = map(pathlib.Path, sys.argv[1:])
allowed = {line.strip() for line in selected.read_text().splitlines() if line.strip()}
done = set()
for path in root.rglob("output.jsonl"):
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = str(row.get("instance_id") or "")
        if task_id in allowed and not row.get("error") and row.get("history"):
            done.add(task_id)
print(len(done))
PY
}

build_remaining() {
  "$PY" - "$1" "$2" "$3" <<'PY'
import json
import pathlib
import sys

selected, root, output = map(pathlib.Path, sys.argv[1:])
done = set()
for path in root.rglob("output.jsonl"):
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row.get("error") and row.get("history") and row.get("instance_id"):
            done.add(str(row["instance_id"]))
ordered = [line.strip() for line in selected.read_text().splitlines() if line.strip()]
remaining = [task_id for task_id in ordered if task_id not in done]
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(remaining) + ("\n" if remaining else ""))
print(len(remaining))
PY
}

judge_count() {
  "$PY" - "$1" "$2" <<'PY'
import json
import pathlib
import sys

path, selected = map(pathlib.Path, sys.argv[1:])
allowed = {line.strip() for line in selected.read_text().splitlines() if line.strip()}
rows = {}
if path.is_file():
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = str(row.get("instance_id") or "")
        if task_id in allowed and row.get("status") in {"resolved", "unresolved"}:
            rows[task_id] = row["status"]
print(len(rows))
PY
}

start_judge() {
  local generation="$1" selected="$2" output="$3" log="$4"
  nohup "$PY" -u "$PROJECT/scripts/follow_gaia_local_judge.py" \
    --input-glob "$generation/**/*/output.jsonl" --output "$output" \
    --select "$selected" --base-url "http://127.0.0.1:$SERVICE" \
    --api-key token-mica --model "$JUDGE_MODEL" --workers 2 --interval 30 \
    >>"$log" 2>&1 </dev/null &
  JUDGE_PID=$!
}

run_generation_stage() {
  local generation="$1" selected="$2" note="$3" feedback_file="${4:-}"
  local remaining_file="$generation/remaining.txt" remaining judge="$generation/judge.jsonl"
  mkdir -p "$generation"
  start_judge "$generation" "$selected" "$judge" "$generation/judge.log"
  while true; do
    remaining=$(build_remaining "$selected" "$generation" "$remaining_file")
    [[ "$remaining" == 0 ]] && break
    extra=()
    [[ -n "$feedback_file" ]] && extra+=(--feedback-file "$feedback_file")
    if [[ "$METHOD" == adamast_inspired ]]; then
      [[ -s "$TAXONOMY" ]] || exit 4
      extra+=(--adaptive-taxonomy "$TAXONOMY")
    fi
    (
      cd "$BENCH"
      "$PY" -m benchmarks.gaia.run_infer "$LLM_CONFIG" \
        --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 0 \
        --select "$remaining_file" --output-dir "$generation" --note "$note" \
        --dataset gaia-benchmark/GAIA --level 2023_all --split validation \
        --max-iterations 500 --critic pass --enable-condenser \
        --condenser-max-size 240 --condenser-keep-first 2 "${extra[@]}"
    ) >>"$generation/generation.log" 2>&1 || true
    sleep 30
  done
  expected=$(wc -l <"$selected")
  while [[ "$(judge_count "$judge" "$selected")" != "$expected" ]]; do sleep 30; done
  kill -TERM "$JUDGE_PID" 2>/dev/null || true
  wait "$JUDGE_PID" 2>/dev/null || true
}

write_unresolved() {
  "$PY" - "$1" "$2" "$3" <<'PY'
import json
import pathlib
import sys

judge, selected, output = map(pathlib.Path, sys.argv[1:])
allowed = [line.strip() for line in selected.read_text().splitlines() if line.strip()]
rows = {}
for line in judge.read_text(errors="replace").splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if row.get("status") in {"resolved", "unresolved"}:
        rows[str(row.get("instance_id"))] = row["status"]
unresolved = [task_id for task_id in allowed if rows.get(task_id) == "unresolved"]
output.write_text("\n".join(unresolved) + ("\n" if unresolved else ""))
output.with_suffix(".json").write_text(json.dumps(unresolved, indent=2) + "\n")
print(len(unresolved))
PY
}

build_feedback() {
  local generation="$1" selected="$2" analysis="$3" feedback="$4"
  local trajectories="$analysis/trajectories" selected_json="${selected%.txt}.json"
  mkdir -p "$analysis"
  "$PY" "$PROJECT/scripts/export_gaia_history_to_mica_trajectories.py" \
    --input-glob "$generation/**/*/output.jsonl" --select "$selected" \
    --output-dir "$trajectories"
  flags=(--dry-run --locator tracerv2 --max-rounds 3 --act-max-iterations 500)
  skills="$ZERO"; memory="$analysis/memory"
  case "$METHOD" in
    agenttracer|llm_judge) flags+=(--feedback-baseline "$METHOD") ;;
    mica_l1) flags+=(--no-mi --freeze-skills) ;;
    mica_l2) flags+=(--freeze-skills) ;;
    mica_l3)
      [[ -f "$TRAINED/frozen_manifest.json" ]] || return 4
      skills="$TRAINED/skills"; memory="$TRAINED/memory"; flags+=(--freeze-skills)
      ;;
  esac
  "$PY" -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$trajectories" --task-file "$selected_json" \
    --skills-dir "$skills" --memory-dir "$memory" --library "$ZERO/library.json" \
    --output-dir "$analysis/results" --rewind-output-dir "$analysis/rewind" \
    --resume-results "$analysis/results/results.jsonl" "${flags[@]}" \
    >"$analysis/feedback.log" 2>&1
  "$PY" - "$analysis/results/results.jsonl" "$feedback" <<'PY'
import json
import pathlib
import sys

source, output = map(pathlib.Path, sys.argv[1:])
feedback = {}
for line in source.read_text(errors="replace").splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    rounds = row.get("rounds") or []
    if row.get("task_id") and rounds and rounds[0].get("ca_feedback"):
        feedback[str(row["task_id"])] = str(rounds[0]["ca_feedback"])
output.write_text(json.dumps(feedback, ensure_ascii=False, indent=2) + "\n")
print(len(feedback))
PY
}

merge_statuses() {
  "$PY" - "$SELECT" "$OUT" <<'PY'
import json
import os
import pathlib
import sys

selected, root = map(pathlib.Path, sys.argv[1:])
status = {}
for judge in [
    root / "initial/judge.jsonl",
    *sorted(root.glob("round*/generation/judge.jsonl")),
]:
    if not judge.is_file():
        continue
    for line in judge.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") in {"resolved", "unresolved"}:
            task_id = str(row.get("instance_id") or "")
            if status.get(task_id) != "resolved":
                status[task_id] = row["status"]
allowed = [line.strip() for line in selected.read_text().splitlines() if line.strip()]
if set(status) != set(allowed):
    raise SystemExit(f"GAIA binary coverage mismatch: {len(status)}/{len(allowed)}")
output = root / "official/status.jsonl"
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
temporary.write_text("".join(json.dumps(
    {"instance_id": task_id, "status": status[task_id], "source": "GAIA local Judge"},
    sort_keys=True,
) + "\n" for task_id in sorted(status)))
os.replace(temporary, output)
PY
}

run_generation_stage "$OUT/initial" "$SELECT" "${RUN_TAG}_${METHOD}_gaia_fresh_full165"
current_generation="$OUT/initial"
current_judge="$OUT/initial/judge.jsonl"
current_select="$OUT/initial/unresolved.txt"
write_unresolved "$current_judge" "$SELECT" "$current_select" >/dev/null

if [[ "$METHOD" == adamast_inspired ]]; then
  merge_statuses
  touch "$OUT/.complete"
  exit 0
fi

for round in 1 2 3; do
  [[ -s "$current_select" ]] || break
  previous_select="$current_select"
  analysis="$OUT/round${round}/analysis"
  feedback="$OUT/round${round}/feedback.json"
  build_feedback "$current_generation" "$current_select" "$analysis" "$feedback"
  expected_feedback=$(wc -l <"$current_select")
  [[ "$(jq 'length' "$feedback")" == "$expected_feedback" ]] || exit 5
  run_generation_stage "$OUT/round${round}/generation" "$current_select" \
    "${RUN_TAG}_${METHOD}_gaia_feedback_round${round}" "$feedback"
  current_generation="$OUT/round${round}/generation"
  current_judge="$current_generation/judge.jsonl"
  current_select="$OUT/round${round}/unresolved.txt"
  write_unresolved "$current_judge" "$previous_select" "$current_select" >/dev/null
done

merge_statuses
touch "$OUT/.complete"
