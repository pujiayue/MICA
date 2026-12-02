#!/usr/bin/env bash
set -euo pipefail

ROOT=/new_disk1/jiayue_pu_data/code_ready
BENCH=$ROOT/official_benchmarks/sources/openhands-benchmarks
QUEUE=/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801
OUT=/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801
GAIA_OUT=${GAIA_OUT:-$OUT/outputs/gaia_repair_20260805_v3}
worker=${1:?worker 0..3}
case "$worker" in
  0) config=.llm_config/qwen35_9b_local_gpu4.json ;;
  1) config=.llm_config/qwen35_9b_local_gpu5.json ;;
  2) config=.llm_config/qwen35_9b_remote_gpu0.json ;;
  3) config=.llm_config/qwen35_9b_remote_gpu1.json ;;
esac
select=$OUT/records/gaia/repair_20260805/worker${worker}.txt
mkdir -p "$(dirname "$select")" "$OUT/logs" "$GAIA_OUT"
export DOCKER_HOST=unix:///tmp/xdg-run-1016-datasets/docker.sock
export XDG_RUNTIME_DIR=/tmp/xdg-run-1016-datasets
export GAIA_DATASET_ROOT=/new_disk1/jiayue_pu_data/datasets/GAIA
export GAIA_IMAGE_TARGET=binary-minimal
export CONVERSATION_TIMEOUT=10800
export OPENHANDS_SUPPRESS_BANNER=1
export TAVILY_API_KEY=${TAVILY_API_KEY}
export GAIA_DISABLE_TAVILY_MCP=0
export NO_PROXY=localhost,127.0.0.1,183.174.228.138,183.174.228.159
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "$BENCH"
exec .venv/bin/python -m benchmarks.gaia.run_infer "$config" \
  --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 0 \
  --select "$select" --output-dir "$GAIA_OUT" \
  --note "qwen35_9b_gaia_repair_20260805_worker${worker}" \
  --dataset gaia-benchmark/GAIA --level 2023_all --split validation \
  --max-iterations 500 --critic pass --enable-condenser \
  --condenser-max-size 240 --condenser-keep-first 2
