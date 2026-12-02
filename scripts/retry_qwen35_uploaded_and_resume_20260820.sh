#!/usr/bin/env bash
set -u

ROOT="/new_disk4/jiayue_pu/MICA"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
OUT="/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="183.174.228.138,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export MICA_OFFLINE_BUILD=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
export OPENHANDS_SUPPRESS_BANNER=1

run_one() {
  local short="$1" dataset="$2" config="$3" select="$4" log="$5"
  cd "$BENCH"
  exec env CUDA_VISIBLE_DEVICES="" .venv/bin/python -m benchmarks.swebench.run_infer "$config" \
    --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 0 \
    --select "$select" --output-dir "$OUT/outputs/$short" \
    --note "qwen35_9b_${short}_uploaded_retry_20260820_offline" \
    --dataset "$dataset" --split test --max-iterations 500 \
    --critic finish_with_production_patch >>"$log" 2>&1
}

mkdir -p "$OUT/logs"
case "${1:-}" in
  verified)
    run_one verified "princeton-nlp/SWE-bench_Verified" .llm_config/qwen35_9b_remote_gpu0.json \
      "$OUT/records/verified_missing_with_uploaded_images_20260819.txt" \
      "$OUT/logs/qwen35_verified_retry_20260820_offline.log" ;;
  lite)
    run_one lite "princeton-nlp/SWE-bench_Lite" .llm_config/qwen35_9b_remote_gpu1.json \
      "$OUT/records/lite_missing_with_uploaded_images_20260819.txt" \
      "$OUT/logs/qwen35_lite_retry_20260820_offline.log" ;;
  *) echo "usage: $0 verified|lite" >&2; exit 2 ;;
esac
