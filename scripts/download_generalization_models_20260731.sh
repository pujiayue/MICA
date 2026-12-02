#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT=/new_disk4/jiayue_pu/data_disk1/models
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="${MODEL_ROOT}/.hf_home"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export http_proxy=http://127.0.0.1:8118
export https_proxy=http://127.0.0.1:8118
export HTTP_PROXY="${http_proxy}"
export HTTPS_PROXY="${https_proxy}"

verify_model() {
  local local_dir=$1
  python - "${local_dir}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
missing = [
    str(path)
    for path in (root / "config.json", root / "tokenizer_config.json")
    if not path.is_file()
]
indexes = sorted(root.glob("*safetensors.index.json"))
if not indexes:
    missing.append("safetensors index")
for index_path in indexes:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    for filename in set(data.get("weight_map", {}).values()):
        path = root / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path))
incomplete = list(root.rglob("*.incomplete"))
missing.extend(str(path) for path in incomplete)
if missing:
    print("Model verification incomplete:", *missing[:20], sep="\n  ", file=sys.stderr)
    raise SystemExit(1)
print(f"Model verification passed: {root}")
PY
}

download_model() {
  local repo_id=$1
  local revision=$2
  local local_dir=$3
  shift 3
  mkdir -p "${local_dir}"
  local attempt
  for attempt in $(seq 1 1000); do
    if ionice -c3 nice -n 10 hf download "${repo_id}" \
      --revision "${revision}" \
      --local-dir "${local_dir}" \
      --max-workers 4 \
      "$@" && verify_model "${local_dir}"; then
      return 0
    fi
    echo "Download/verification attempt ${attempt}/1000 failed for ${repo_id}; retrying." >&2
    sleep 30
  done
  echo "Download failed after 1000 attempts: ${repo_id}" >&2
  return 1
}

case "${1:-all}" in
  gpt-oss-20b)
    download_model \
      openai/gpt-oss-20b \
      6cee5e81ee83917806bbde320786a8fb61efebee \
      "${MODEL_ROOT}/openai/gpt-oss-20b" \
      --exclude 'original/*' 'metal/*'
    ;;
  qwen3.5-4b)
    download_model \
      Qwen/Qwen3.5-4B \
      851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
      "${MODEL_ROOT}/Qwen/Qwen3.5-4B"
    ;;
  qwen3.5-9b)
    download_model \
      Qwen/Qwen3.5-9B \
      c202236235762e1c871ad0ccb60c8ee5ba337b9a \
      "${MODEL_ROOT}/Qwen/Qwen3.5-9B"
    ;;
  qwen3.5-27b)
    echo "Qwen3.5-27B was retired from the experiment plan on 2026-08-27; use qwen3.5-4b." >&2
    exit 3
    ;;
  all)
    "$0" gpt-oss-20b
    "$0" qwen3.5-4b
    "$0" qwen3.5-9b
    ;;
  *)
    echo "Usage: $0 {all|gpt-oss-20b|qwen3.5-4b|qwen3.5-9b}" >&2
    exit 2
    ;;
esac
