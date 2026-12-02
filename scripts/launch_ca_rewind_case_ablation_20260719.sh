#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
WORK_DIR="data/evaluation/ca_rewind_case_ablation_${RUN_STAMP}"
COMBINED_TRAJ_DIR="data/trajectories/official_qwen36_ca_rewind_cases_combined_${RUN_STAMP}"
TASK_FILE="${WORK_DIR}/ca_rewind_case_ids.json"
STATE_FILE="${WORK_DIR}/case_major_state.json"
CONFIG_DIR="${WORK_DIR}/configs"
CASE_TASK_DIR="${WORK_DIR}/case_taskfiles"
mkdir -p "${WORK_DIR}" "${CONFIG_DIR}" "${COMBINED_TRAJ_DIR}" "${CASE_TASK_DIR}" logs/ca_rewind_case_ablation_20260719

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

"${PYTHON_BIN}" - <<'PY' "${WORK_DIR}" "${COMBINED_TRAJ_DIR}" "${TASK_FILE}" "${CONFIG_DIR}"
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

work_dir = Path(sys.argv[1])
combined_traj_dir = Path(sys.argv[2])
task_file = Path(sys.argv[3])
config_dir = Path(sys.argv[4])

manual_dir = Path("data/trajectories/official_qwen36_baseline_unresolved_20260718")
auto_dir = Path("data/trajectories/official_qwen36_ca_rewind_auto_20260718")

seen = set()
ids = []
for src_dir in (manual_dir, auto_dir):
    for fp in sorted(src_dir.glob("*.jsonl")):
        try:
            first = fp.read_text().splitlines()[0]
            task_id = json.loads(first).get("task_id")
        except Exception:
            continue
        if not task_id or task_id in seen:
            continue
        seen.add(task_id)
        ids.append(task_id)
        dst = combined_traj_dir / fp.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(fp.resolve(), dst)

task_file.write_text(json.dumps(ids, indent=2) + "\n")

base_qwen = yaml.safe_load(Path("experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml").read_text())
global_cfg = yaml.safe_load(Path("config.yaml").read_text())
deepseek_src = yaml.safe_load(Path("experiments/final_3layer/config_ca_deepseek.yaml").read_text())

locator_strong = global_cfg["llm"]["locator_strong"]

qwen_gptloc = dict(base_qwen)
qwen_gptloc["llm"] = dict(base_qwen["llm"])
qwen_gptloc["llm"]["locator_strong"] = dict(locator_strong)

qwen_qwenloc = dict(base_qwen)
qwen_qwenloc["llm"] = dict(base_qwen["llm"])
qwen_qwenloc["llm"].pop("locator_strong", None)

deepseek_gptloc = dict(base_qwen)
deepseek_gptloc["llm"] = dict(base_qwen["llm"])
deepseek_gptloc["llm"]["critical_agent"] = dict(deepseek_src["llm"]["critical_agent"])
deepseek_gptloc["llm"]["locator_strong"] = dict(locator_strong)

for name, cfg in {
    "qwen_8010_gpt55_locator.yaml": qwen_gptloc,
    "qwen_8010_qwen_locator.yaml": qwen_qwenloc,
    "deepseek_8010_gpt55_locator.yaml": deepseek_gptloc,
}.items():
    (config_dir / name).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False))

manifest = {
    "run_stamp": work_dir.name.rsplit("_", 1)[-1],
    "n_cases": len(ids),
    "task_file": str(task_file),
    "combined_traj_dir": str(combined_traj_dir),
    "configs": sorted(p.name for p in config_dir.glob("*.yaml")),
    "case_ids": ids,
}
(work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY

if [[ "${PREP_ONLY:-0}" == "1" ]]; then
  echo "PREP_ONLY=1; prepared manifest/configs only."
  exit 0
fi

run_exp() {
  local tag="$1"
  local case_id="$2"
  shift
  shift
  local safe_case="${case_id//[^A-Za-z0-9_]/_}"
  local log_path="logs/ca_rewind_case_ablation_20260719/${safe_case}_${tag}_${RUN_STAMP}.log"
  echo "===== START case=${case_id} ${tag} $(date '+%F %T %Z') =====" | tee -a "${WORK_DIR}/orchestrator.log"
  echo "log=${log_path}" | tee -a "${WORK_DIR}/orchestrator.log"
  set +e
  "${PYTHON_BIN}" scripts/run_ca_rewind_loop.py "$@" 2>&1 | tee -a "${log_path}"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END case=${case_id} ${tag} rc=${rc} $(date '+%F %T %Z') =====" | tee -a "${WORK_DIR}/orchestrator.log"
  if [[ "${rc}" -ne 0 ]]; then
    echo "case=${case_id} ${tag} failed with rc=${rc}; continuing to next queued experiment." | tee -a "${WORK_DIR}/orchestrator.log"
  fi
  return "${rc}"
}

COMMON_ARGS=(
  --traj-dir "${COMBINED_TRAJ_DIR}"
  --swebench-only
  --locator multi_candidate_mi
  --max-rounds 4
  --no-skill-evol
  --freeze-skills
  --skills-dir experiments/final_3layer/data/skills
  --memory-dir "${WORK_DIR}/memory"
  --library data/skills/library_diverse.json
)

refresh_cases() {
  "${PYTHON_BIN}" - <<'PY' "${WORK_DIR}" "${COMBINED_TRAJ_DIR}" "${TASK_FILE}" "${CONFIG_DIR}"
import json
import os
import sys
from pathlib import Path

work_dir = Path(sys.argv[1])
combined_traj_dir = Path(sys.argv[2])
task_file = Path(sys.argv[3])
manual_dir = Path("data/trajectories/official_qwen36_baseline_unresolved_20260718")
auto_dir = Path("data/trajectories/official_qwen36_ca_rewind_auto_20260718")

seen = set()
ids = []
for src_dir in (manual_dir, auto_dir):
    for fp in sorted(src_dir.glob("*.jsonl")):
        try:
            task_id = json.loads(fp.read_text().splitlines()[0]).get("task_id")
        except Exception:
            continue
        if not task_id or task_id in seen:
            continue
        seen.add(task_id)
        ids.append(task_id)
        dst = combined_traj_dir / fp.name
        if not dst.exists():
            os.symlink(fp.resolve(), dst)
task_file.write_text(json.dumps(ids, indent=2) + "\n")
print("\n".join(ids))
PY
}

mark_done() {
  local case_id="$1"
  local tag="$2"
  "${PYTHON_BIN}" - <<'PY' "${STATE_FILE}" "${case_id}" "${tag}"
import json
import sys
from datetime import datetime
from pathlib import Path

path = Path(sys.argv[1])
case_id = sys.argv[2]
tag = sys.argv[3]
state = json.loads(path.read_text()) if path.exists() else {"done": {}}
state.setdefault("done", {}).setdefault(case_id, {})[tag] = datetime.now().isoformat()
path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
PY
}

is_done() {
  local case_id="$1"
  local tag="$2"
  "${PYTHON_BIN}" - <<'PY' "${STATE_FILE}" "${case_id}" "${tag}"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
case_id = sys.argv[2]
tag = sys.argv[3]
if not path.exists():
    sys.exit(1)
state = json.loads(path.read_text())
sys.exit(0 if tag in state.get("done", {}).get(case_id, {}) else 1)
PY
}

run_case_exp() {
  local case_id="$1"
  local tag="$2"
  shift 2
  local safe_case="${case_id//[^A-Za-z0-9_]/_}"
  local case_task_file="${CASE_TASK_DIR}/${safe_case}.json"
  printf '[\"%s\"]\n' "${case_id}" > "${case_task_file}"
  if is_done "${case_id}" "${tag}"; then
    echo "===== SKIP case=${case_id} ${tag}; already marked done =====" | tee -a "${WORK_DIR}/orchestrator.log"
    return
  fi
  if run_exp "${tag}" "${case_id}" \
    "${COMMON_ARGS[@]}" \
    --task-file "${case_task_file}" \
    "$@"; then
    mark_done "${case_id}" "${tag}"
  else
    echo "===== NOT MARKED DONE case=${case_id} ${tag} =====" | tee -a "${WORK_DIR}/orchestrator.log"
  fi
}

while true; do
  mapfile -t CASE_IDS < <(refresh_cases)
  for case_id in "${CASE_IDS[@]}"; do
    [[ -z "${case_id}" ]] && continue
    run_case_exp "${case_id}" "e72_mi_qwen_ca_gpt55loc" \
      --config "${CONFIG_DIR}/qwen_8010_gpt55_locator.yaml" \
      --exp-tag "e72_mi_qwen_ca_gpt55loc_${case_id//[^A-Za-z0-9_]/_}_${RUN_STAMP}"

    run_case_exp "${case_id}" "e73_mi_deepseek_ca_gpt55loc" \
      --config "${CONFIG_DIR}/deepseek_8010_gpt55_locator.yaml" \
      --no-thinking \
      --exp-tag "e73_mi_deepseek_ca_gpt55loc_${case_id//[^A-Za-z0-9_]/_}_${RUN_STAMP}"

    run_case_exp "${case_id}" "e74_mi_qwen_ca_qwenloc" \
      --config "${CONFIG_DIR}/qwen_8010_qwen_locator.yaml" \
      --no-strong-locator \
      --exp-tag "e74_mi_qwen_ca_qwenloc_${case_id//[^A-Za-z0-9_]/_}_${RUN_STAMP}"

    run_case_exp "${case_id}" "e71_mi_net_nomi_gpt55loc" \
      --config "${CONFIG_DIR}/qwen_8010_gpt55_locator.yaml" \
      --no-mi \
      --exp-tag "e71_mi_net_nomi_gpt55loc_${case_id//[^A-Za-z0-9_]/_}_${RUN_STAMP}"
  done
  echo "===== case-major poll complete $(date '+%F %T %Z'); sleeping ${POLL_SECONDS:-300}s =====" | tee -a "${WORK_DIR}/orchestrator.log"
  sleep "${POLL_SECONDS:-300}"
done
