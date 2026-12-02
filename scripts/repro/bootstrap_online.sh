#!/usr/bin/env bash
# The only release script allowed to use Git/Hugging Face/GHCR/Docker Hub.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
source scripts/repro/runtime_env.sh

dataset="${1:?usage: bootstrap_online.sh swe_lite|swe_verified|gaia}"
case "$dataset" in
  swe_lite) hf_dataset=princeton-nlp/SWE-bench_Lite; select=data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt ;;
  swe_verified) hf_dataset=princeton-nlp/SWE-bench_Verified; select=data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt ;;
  gaia) hf_dataset=; select=data/splits/gaia_protocol_20260826/gaia_test35.txt ;;
  *) printf 'dataset is not in the paper allowlist: %s\n' "$dataset" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 MICA_OFFLINE_BUILD=0
uv sync --frozen --extra dev --link-mode copy
(
  cd integrations/openhands-benchmarks
  uv sync --frozen --link-mode copy
)
integrations/openhands-benchmarks/.venv/bin/python \
  scripts/repro/download_datasets.py --dataset "$dataset"

if [[ "$dataset" == swe_* ]]; then
  (
    cd integrations/openhands-benchmarks
    uv run --no-sync python -m benchmarks.swebench.build_images \
      --dataset "$hf_dataset" --split test --select "$REPO_ROOT/$select" \
      --max-workers "${MICA_IMAGE_BUILD_WORKERS:-2}" --max-retries 5
  )
fi

# Capture all locally available evaluation images by immutable image ID.  The
# subsequent formal run verifies this lock and never contacts a registry.
mapfile -t images < <(docker image ls --format '{{.Repository}}:{{.Tag}}' | \
  awk '$1 ~ /(swebench|sweb\.eval|eval-agent-server|eval-builder|eval-base|gaia)/ && $1 !~ /<none>/' | sort -u)
if ((${#images[@]} == 0)); then
  printf 'No benchmark Docker images were found after bootstrap.\n' >&2
  exit 5
fi
"$MICA_PYTHON" scripts/repro/docker_lock.py --write "${images[@]}"
"$MICA_PYTHON" scripts/repro/preflight.py --profile evaluation --dataset "$dataset"

printf 'Bootstrap complete. Disconnect/disable external network before the formal run.\n'
