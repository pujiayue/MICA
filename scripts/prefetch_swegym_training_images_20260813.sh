#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
TASKS="$ROOT/mica_project/data/splits/mica_skills_training_20260810/swegym_train_valid_failures_299.json"
PARQUET="/new_disk4/jiayue_pu/data_disk1/datasets/SWE-Gym/SWE-Gym/data/train-00000-of-00001.parquet"
OUT="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"

export DOCKER_HOST="$SOCKET"
mkdir -p "$OUT/images" "$OUT/logs"

"$PY" - "$TASKS" "$PARQUET" "$OUT/images/required_images.txt" <<'PY'
import json
import pathlib
import sys
import pyarrow.parquet as pq

tasks_path, parquet_path, output_path = map(pathlib.Path, sys.argv[1:])
selected = set(json.loads(tasks_path.read_text()))
ids = {
    str(value)
    for value in pq.read_table(parquet_path, columns=["instance_id"])
    .column("instance_id").to_pylist()
    if str(value) in selected
}
if ids != selected:
    raise SystemExit(f"metadata missing {len(selected - ids)} selected task IDs")
images = [
    "xingyaoww/sweb.eval.x86_64."
    + instance_id.lower().replace("__", "_s_")
    + ":latest"
    for instance_id in sorted(ids)
]
output_path.write_text("\n".join(images) + "\n")
PY

while IFS= read -r canonical; do
  [[ -n "$canonical" ]] || continue
  if docker image inspect "$canonical" >/dev/null 2>&1; then
    continue
  fi
  pulled=false
  for mirror in docker.m.daocloud.io dockerhub.timeweb.cloud; do
    mirrored="${mirror}/${canonical}"
    printf '[%s] pull %s\n' "$(date -Is)" "$mirrored"
    if timeout 7200 docker pull "$mirrored"; then
      docker tag "$mirrored" "$canonical"
      printf '%s\n' "$canonical" >>"$OUT/images/loaded_images.txt"
      pulled=true
      break
    fi
  done
  if [[ "$pulled" != true ]]; then
    printf '%s\n' "$canonical" >>"$OUT/images/failed_images.txt"
  fi
done <"$OUT/images/required_images.txt"
