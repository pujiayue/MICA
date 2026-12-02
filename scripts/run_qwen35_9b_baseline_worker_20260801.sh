#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
THREE_DATASETS_GATE="$QUEUE/gate/verified_lite_gaia_all_models_methods_complete"
worker="${1:?worker 0..3 is required}"

case "$worker" in
  # The Qwen3.5 baseline is isolated on the two A6000 services on server 159.
  # Workers 0/2 share remote GPU0 and workers 1/3 share remote GPU1.  Local
  # GPUs 4/5 are reserved for the Qwen3.6 comparison matrix.
  0) config=".llm_config/qwen35_9b_remote_gpu0.json" ;;
  1) config=".llm_config/qwen35_9b_remote_gpu1.json" ;;
  2) config=".llm_config/qwen35_9b_remote_gpu0.json" ;;
  3) config=".llm_config/qwen35_9b_remote_gpu1.json" ;;
  *) printf 'invalid worker: %s\n' "$worker" >&2; exit 2 ;;
esac
hybrid_config="${config%.json}_hybrid.json"

mkdir -p "$OUT/outputs" "$OUT/eval" "$OUT/logs" "$OUT/records"
log="$OUT/logs/worker${worker}.log"
export DOCKER_HOST="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"
export XDG_RUNTIME_DIR="${MICA_DATASET_XDG_RUNTIME_DIR:-/tmp/xdg-run-1016-datasets}"
export OPENHANDS_IMAGE_BUILD_LOCK="/tmp/openhands-image-build-old-daemon.lock"
export OPENHANDS_BUILDKIT_CACHE_MODE="off"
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
export LITELLM_LOCAL_MODEL_COST_MAP=True
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export no_proxy="$NO_PROXY"
export MICA_OFFLINE_BUILD=1
export OPENHANDS_SUPPRESS_BANNER=1
export GAIA_DATASET_ROOT="/new_disk1/jiayue_pu_data/datasets/GAIA"
export GAIA_IMAGE_TARGET="binary-minimal"
export CONVERSATION_TIMEOUT="10800"
export TAVILY_API_KEY="${TAVILY_API_KEY}"
export GAIA_DISABLE_TAVILY_MCP="0"
GENERATION_WORKERS="${QWEN35_GENERATION_WORKERS:-1}"
# Leave the repository source canonical by default.  A proxy may be supplied
# explicitly only after it has been verified from inside the Docker network;
# the previously tested public proxy returned HTTP 403 there.
unset HYBRID_GITHUB_PROXY_PREFIX
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

log_line() {
  printf '[%s] [worker%s] %s\n' "$(date -Is)" "$worker" "$*" | tee -a "$log"
}

archive_retryable_errors() {
  local run_root="$1"
  local phase="$2"
  local stamp
  stamp="$(date +%Y%m%dT%H%M%S)"
  RETRYABLE_ARCHIVED=0
  mkdir -p "$OUT/records/$phase/worker$worker"
  while IFS= read -r -d '' run_dir; do
    local errors="$run_dir/output_errors.jsonl"
    if [[ -s "$errors" ]]; then
      local retryable_count
      # The publication protocol accepts only a completed generation followed
      # by a binary official verdict.  MaxIterationsReached and every other
      # generation error therefore remain retryable; none may become an
      # assumed verdict or a permanent SDK resume marker.
      retryable_count="$(jq -r 'select(.error != null) | .instance_id' \
        "$errors" | sort -u | wc -l)"
      RETRYABLE_ARCHIVED=$((RETRYABLE_ARCHIVED + retryable_count))
      # Preserve the audit journal with a metadata-only rename instead of a
      # full copy on the shared Docker data filesystem.
      mv "$errors" "$OUT/records/$phase/worker$worker/output_errors.$stamp.jsonl"
    fi
    local attempt
    for attempt in "$run_dir"/output.critic_attempt_*.jsonl; do
      [[ -f "$attempt" ]] || continue
      [[ "${MICA_LOW_IO_MODE:-0}" == 1 ]] && continue
      jq -e 'select(.error != null)' "$attempt" >/dev/null 2>&1 || continue
      local temporary="${attempt}.retry_filter.tmp"
      jq -c 'select(.error == null)' "$attempt" >"$temporary" \
        && mv "$temporary" "$attempt"
    done
    : >"$errors"
  done < <(find "$run_root" -type d -name "*qwen35_9b_${phase}_worker${worker}*" -print0 2>/dev/null)
}

build_remaining_once_select() {
  local phase="$1" source_select="$2" generation_name="$3" output_select="$4"
  python - "$phase" "$source_select" "$generation_name" "$output_select" "$OUT" <<'PY'
import json
import pathlib
import subprocess
import sys

phase, source_raw, generation_name, output_raw, out_raw = sys.argv[1:]
source = pathlib.Path(source_raw)
output = pathlib.Path(output_raw)
root = pathlib.Path(out_raw)
attempted = set()

def ingest(path):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = row.get("instance_id") or row.get("id") or row.get("task_id")
        if value:
            attempted.add(str(value))

generation = root / "outputs" / generation_name
for name in ("output.jsonl",):
    for path in generation.rglob(name):
        ingest(path)
for path in (root / "eval" / f"{phase}_official").glob("*/status.json"):
    try:
        row = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    value = row.get("instance_id") or path.parent.name.replace("--", "__")
    if row.get("status") in {"resolved", "unresolved"}:
        attempted.add(str(value))

ordered = [line.strip() for line in source.read_text().splitlines() if line.strip()]
remaining = [value for value in ordered if value not in attempted]

# Keep GPU-serving time ahead of registry waits.  A missing base/runtime image
# is still retained in this same one-attempt queue, but is moved behind every
# case whose image is already local.  This follows the experiment policy:
# attempt once, record the infrastructure failure, then continue instead of
# leaving the remote A6000 idle on repeated Docker Hub timeouts.
if phase in {"verified", "lite"} and remaining:
    try:
        proc = subprocess.run(
            ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        tags = proc.stdout.lower() if proc.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        tags = ""

    def image_is_local(instance_id):
        # `org__repo-N` appears in SWE image tags as `repo-N`; matching the
        # repository-qualified tail avoids depending on a particular SDK SHA.
        tail = instance_id.split("__", 1)[-1].lower()
        return tail in tags

    local_first = [value for value in remaining if image_is_local(value)]
    missing_last = [value for value in remaining if not image_is_local(value)]
    remaining = local_first + missing_last
    # The caller's output path already encodes worker ID; keep an adjacent,
    # auditable list without requiring another command-line argument.
    missing_path = output.with_name("missing_local_image_deferred.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    missing_path.write_text("\n".join(missing_last) + ("\n" if missing_last else ""))
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(remaining) + ("\n" if remaining else ""))
print(len(remaining))
PY
}

run_swe_once() {
  local short="$1"
  local dataset="$2"
  local select="$QUEUE/shards/qwen35_9b_core/${short}.worker${worker}.txt"
  [[ -s "$select" ]] || return 0
  local once_select="$OUT/records/$short/worker$worker/remaining_once.txt"
  local remaining
  archive_retryable_errors "$OUT/outputs/$short" "$short"
  log_line "phase=$short archived_retryable_errors=$RETRYABLE_ARCHIVED"
  remaining="$(build_remaining_once_select "$short" "$select" "$short" "$once_select")"
  log_line "phase=$short one_attempt_remaining=$remaining"
  [[ "$remaining" == "0" ]] && return 0
  local note="qwen35_9b_${short}_worker${worker}"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer "$config" \
      --workspace docker --num-workers "$GENERATION_WORKERS" \
      --n-critic-runs 1 --max-retries 0 \
      --select "$once_select" --output-dir "$OUT/outputs/$short" --note "$note" \
      --dataset "$dataset" --split test --max-iterations 500 \
      --critic finish_with_production_patch
  ) >>"$log" 2>&1 || true
  log_line "phase=$short single pass complete"
}

run_gaia_until_clean() {
  local select="$QUEUE/shards/qwen35_9b_core/gaia.worker${worker}.txt"
  [[ -s "$select" ]] || return 0
  local once_select="$OUT/records/gaia/worker$worker/remaining_once.txt"
  local remaining
  archive_retryable_errors "$OUT/outputs/gaia" gaia
  log_line "phase=gaia archived_retryable_errors=$RETRYABLE_ARCHIVED"
  remaining="$(build_remaining_once_select gaia "$select" gaia "$once_select")"
  log_line "phase=gaia one_attempt_remaining=$remaining"
  [[ "$remaining" == "0" ]] && return 0
  local note="qwen35_9b_gaia_worker${worker}"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.gaia.run_infer "$config" \
      --workspace docker --num-workers "$GENERATION_WORKERS" \
      --n-critic-runs 1 --max-retries 0 \
      --select "$once_select" --output-dir "$OUT/outputs/gaia" --note "$note" \
      --dataset gaia-benchmark/GAIA --level 2023_all --split validation \
      --max-iterations 500 --critic pass --enable-condenser \
      --condenser-max-size 240 --condenser-keep-first 2
  ) >>"$log" 2>&1 || true
  log_line "phase=gaia single pass complete"
}

run_hybrid() {
  if [[ ! -f "$THREE_DATASETS_GATE" ]]; then
    log_line "phase=hybrid blocked until Verified+Lite+GAIA full-method gate"
    return 0
  fi
  local select="$QUEUE/shards/qwen35_9b_hybrid/issuelocalize.worker${worker}.txt"
  [[ -s "$select" ]] || return 0
  local once_select="$OUT/records/hybrid/worker$worker/remaining_once.txt"
  local remaining
  remaining="$(build_remaining_once_select hybrid "$select" hybridgym_issuelocalize "$once_select")"
  log_line "phase=hybrid one_attempt_remaining=$remaining"
  [[ "$remaining" == "0" ]] && return 0
  local note="qwen35_9b_hybrid_worker${worker}"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.hybridgym_issuelocalize.run_infer \
      "$hybrid_config" --workspace docker --num-workers "$GENERATION_WORKERS" \
      --n-critic-runs 1 --max-retries 0 --select "$once_select" \
      --output-dir "$OUT/outputs/hybridgym_issuelocalize" --note "$note" \
      --dataset /new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw \
      --split train --max-iterations 30 --critic finish_with_patch \
      --enable-condenser --condenser-max-size 160 --condenser-keep-first 2
  ) >>"$log" 2>&1 || true
  log_line "phase=hybrid single pass complete"
}

trap 'log_line "received stop signal"; exit 0' TERM INT
log_line "Qwen3.5-9B full baseline queue started"
run_swe_once verified princeton-nlp/SWE-bench_Verified
run_gaia_until_clean
run_swe_once lite princeton-nlp/SWE-bench_Lite
run_hybrid
mkdir -p "$OUT/records/workers"
touch "$OUT/records/workers/worker${worker}.one_pass_complete"
log_line "all frozen phases exhausted under one-attempt policy"
