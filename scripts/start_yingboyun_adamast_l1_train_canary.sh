#!/usr/bin/env bash
set -euo pipefail

# The two prior L1 pipelines learn skills with the original direct-GT
# training loop. L1-AdaMAST is the held-out consumer of its new frozen bank.
run=${1:?persistent experiment directory}
code="$run/code_ready"
case_id=sympy__sympy-13773
source=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b/frozen
model=/root/data/models/Qwen3.5-4B
runtime=/root/data/mica_runtime
py="$runtime/venvs/mica-root/bin/python"
serve="$runtime/venvs/vllm-server/bin"
log="$run/logs/${MICA_BOOT_ID:-lite_canary}"
work="$run/lite_training"
scratch=/dev/shm/mica-adamast-l1-20261202
mkdir -p "$log" "$work" "$scratch"
exec 9>"$work/canary.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1
export LITELLM_LOCAL_MODEL_COST_MAP=true
export LD_LIBRARY_PATH="$runtime/conda/mica-py312/lib"
export PATH="$serve:$runtime/bin:$PATH"
export TMPDIR="$scratch"
export VLLM_CACHE_ROOT="$scratch/vllm" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export DOCKER_CONFIG="$run/docker-client" DOCKER_API_VERSION=1.45 DOCKER_BUILDKIT=1
socket=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit)
test -S "$socket"
export DOCKER_HOST="unix://$socket"
export MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1
export MICA_OFFICIAL_TESTSPEC_VALIDATION=1 MICA_PARALLEL_MI_PROBES=1
export MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300
export MICA_ACT_PHYSICAL_GPUS=0 MICA_SERVING_PRECISION=bfloat16 MICA_SERVING_TP_SIZE=1
export MICA_REPO_CACHE="$scratch/repos" MICA_PHASE_LOG_DIR="$work/phase_logs"
export MICA_VLLM_HOOK_PATH="$code/third_party/vLLM-Hook"
sdk="$code/integrations/openhands-benchmarks/vendor/software-agent-sdk"
export PYTHONPATH="$MICA_VLLM_HOOK_PATH/vllm_hook_plugins:$sdk/openhands-sdk:$sdk/openhands-tools:$sdk/openhands-workspace:$code/integrations/openhands-benchmarks:$code"
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
# This Torch/vLLM pair cannot initialize the optional AOT compile path.
export VLLM_USE_AOT_COMPILE=0

test -f "$run/port33984_lite_official_environment_canary/mica-env-ok"
docker image inspect "swebench/sweb.eval.x86_64.sympy_1776_sympy-13773:latest" >/dev/null
cd "$code"
"$py" - "$run" "$case_id" <<'PY'
import json, socket, subprocess, sys
from pathlib import Path

run, case = Path(sys.argv[1]), sys.argv[2]
free = {}
for line in subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).splitlines():
    gpu, size = map(int, line.split(","))
    free[gpu] = size
if free.get(0, 0) < 48_000 or free.get(1, 0) < 50_000:
    raise SystemExit("GPU headroom too small for the Act and MI services")
for port in (19640, 19641, 19642):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
if case not in json.loads((run / "plan/lite/train_failed.json").read_text()):
    raise SystemExit("canary not in the frozen training failure set")
path = run / "lite_training"
(path / "canary.json").write_text(json.dumps([case]) + "\n")
PY
MICA_RUNTIME_ROOT="$work/runtime" MICA_LLM_MODEL="openai/$model" \
  MICA_LLM_BASE_URL=http://127.0.0.1:19640/v1 \
  MICA_CRITICAL_LLM_BASE_URL=http://127.0.0.1:19640/v1 \
  MICA_ERROR_LOCATOR_BASE_URL=http://127.0.0.1:19640/v1 \
  MICA_JUDGE_LLM_BASE_URL=http://127.0.0.1:19640/v1 \
  MICA_ATTN_HOOK_SERVER_URL=http://127.0.0.1:19641 \
  MICA_HS_HOOK_SERVER_URL=http://127.0.0.1:19642 \
  "$py" scripts/repro/render_mica_config.py --dataset swe_lite --output "$work/config.yaml"
"$py" -c 'from mica.act_agent.replay_engine import StepLevelReplayEngine; StepLevelReplayEngine.validate_runtime()'

owned=()
retire() {
  if (("${#owned[@]}")); then
    for pid in "${owned[@]}"; do
      # Negative PID names the newly isolated process group.
      if [[ "$(ps -p "$pid" -o pgid= | tr -d ' ')" == "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
      fi
    done
  fi
}
trap retire EXIT
trap 'exit 143' TERM INT
ready() {
  local pid="$1" port="$2" service_pid
  for ((attempt=0; attempt<180; attempt++)); do
    kill -0 "$pid" 2>/dev/null || return 1
    for service_pid in "${owned[@]}"; do
      kill -0 "$service_pid" 2>/dev/null || return 1
    done
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}
setsid env CUDA_VISIBLE_DEVICES=0 "$serve/vllm" serve "$model" \
  --served-model-name "$model" --dtype bfloat16 --host 127.0.0.1 --port 19640 \
  --api-key token-mica --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --language-model-only --enable-prefix-caching --mamba-cache-mode align \
  --max-model-len 131072 --gpu-memory-utilization 0.50 --max-num-seqs 1 --seed 20260727 \
  >"$log/lite_canary_act.log" 2>&1 &
act=$!
owned+=("$act")
setsid env CUDA_VISIBLE_DEVICES=1 "$serve/python" "$code/scripts/hookllm_server.py" \
  --mode attention --port 19641 --model-path "$model" --attention-config auto \
  --hook-dir "$work/hooks_attention" --gpu-memory-utilization 0.24 --max-model-len 8192 \
  >"$log/lite_canary_attention.log" 2>&1 &
attention=$!
owned+=("$attention")
ready "$attention" 19641
setsid env CUDA_VISIBLE_DEVICES=1 "$serve/python" "$code/scripts/hookllm_server.py" \
  --mode hidden_states --port 19642 --model-path "$model" --hidden-layers 8,16,24 \
  --hook-dir "$work/hooks_hidden_states" --gpu-memory-utilization 0.24 --max-model-len 8192 \
  >"$log/lite_canary_hidden.log" 2>&1 &
hidden=$!
owned+=("$hidden")
ready "$hidden" 19642
ready "$act" 19640

"$py" -u scripts/run_ca_rewind_loop.py --config "$work/config.yaml" \
  --traj-dir "$source/train_trajectories" --training-mode --locator multi_candidate_mi \
  --ground-truth-assisted-training-retry --ground-truth-direct-training \
  --ground-truth-field patch --ground-truth-source swebench_reference_solution_patch_train_only \
  --training-ids "$source/train150.txt" --forbidden-test-ids "$source/test150.txt" \
  --task-file "$work/canary.json" --task-metadata data/swebench_lite_tasks.json \
  --max-rounds 3 --act-max-iterations 500 --rewind-temperature 1.0 --swebench-only \
  --skills-dir "$work/skills" --memory-dir "$work/memory" --library "" \
  --output-dir "$work/generation" --rewind-output-dir "$work/rewind" \
  --validation-protocol official_instance_image_v1 --exp-tag qwen4b-adamast-l1-lite-train
