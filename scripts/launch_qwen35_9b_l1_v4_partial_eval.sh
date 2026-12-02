#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:?usage: $0 snapshot_root agentracer|llmjudge}"
ARM="${2:?usage: $0 snapshot_root agentracer|llmjudge}"
[[ "$ARM" == agentracer || "$ARM" == llmjudge ]] || exit 2
CODE=/root/MICA/code_ready
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
BENCH_PY="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
EVAL="$ROOT/$ARM/evaluation"
SELECT="$ROOT/$ARM/task_ids.json"
MODEL="$(/usr/bin/python3 -S - "$ROOT/overview.json" "$ARM" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['arms'][sys.argv[2]]['model'])
PY
)"
socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$socket" && -s "$SELECT" ]] || { echo "missing Docker socket or case selection" >&2; exit 3; }
mkdir -p "$EVAL"
exec env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
  LITELLM_LOCAL_MODEL_COST_MAP=true HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1 \
  ionice -c3 nice -n 10 "$PY" "$CODE/scripts/run_yingboyun_comparison_official_eval.py" \
  --master-select "$SELECT" --predictions-root "$ROOT/$ARM/predictions" \
  --model "$MODEL" --output-root "$EVAL" \
  --image-manifest "$CODE/data/swebench_lite_image_manifest.tsv" \
  --image-root /root/data/swebench_lite_official_images \
  --dataset-json "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
  --python "$BENCH_PY" --docker-host "unix://$socket" \
  --transport buildkit --buildkit-worker "$CODE/scripts/run_yingboyun_lite_buildkit_case.py" \
  --workers 1 --model-workers 2 --timeout 1800 --max-eval-attempts 3 --retry-seconds 30
