#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
WORK_DIR="data/evaluation/ca_rewind_round_sensitivity_qwen_deepseek_${RUN_STAMP}"
CONFIG_DIR="${WORK_DIR}/configs"
LOG_DIR="logs/ca_round_sensitivity_20260722"
TRAJ_DIR="data/trajectories/official_qwen36_unresolved_13_round_ablation_20260719"
TASK_FILE="${WORK_DIR}/qwen36_unresolved_13_round_sensitivity_task.json"
mkdir -p "${WORK_DIR}" "${CONFIG_DIR}" "${LOG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

"${PYTHON_BIN}" - <<'PY' "${WORK_DIR}" "${CONFIG_DIR}" "${TASK_FILE}" "${TRAJ_DIR}"
import json
import sys
from pathlib import Path

import yaml

work_dir = Path(sys.argv[1])
config_dir = Path(sys.argv[2])
task_file = Path(sys.argv[3])
traj_dir = Path(sys.argv[4])

ids = []
seen = set()
for fp in sorted(traj_dir.glob("*.jsonl")):
    try:
        first = fp.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        task_id = json.loads(first).get("task_id")
    except Exception:
        continue
    if task_id and task_id not in seen:
        seen.add(task_id)
        ids.append(task_id)

if not ids:
    raise SystemExit(f"no task ids found in {traj_dir}")

task_file.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")

base_qwen = yaml.safe_load(Path("experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml").read_text())
deepseek_src = yaml.safe_load(Path("experiments/final_3layer/config_ca_deepseek.yaml").read_text())

deepseek_cfg = dict(base_qwen)
deepseek_cfg["llm"] = dict(base_qwen["llm"])
deepseek_cfg["llm"]["critical_agent"] = dict(deepseek_src["llm"]["critical_agent"])
deepseek_cfg["llm"]["critical_agent"]["enable_thinking"] = False

(config_dir / "qwen_8010_ca.yaml").write_text(
    yaml.safe_dump(base_qwen, sort_keys=False, allow_unicode=False),
    encoding="utf-8",
)
(config_dir / "deepseek_ca_qwen_act_8010.yaml").write_text(
    yaml.safe_dump(deepseek_cfg, sort_keys=False, allow_unicode=False),
    encoding="utf-8",
)

manifest = {
    "run_stamp": work_dir.name.rsplit("_", 1)[-1],
    "traj_dir": str(traj_dir),
    "task_file": str(task_file),
    "n_cases": len(ids),
    "case_ids": ids,
    "configs": ["qwen_8010_ca.yaml", "deepseek_ca_qwen_act_8010.yaml"],
    "rounds": [1, 3, 5],
}
(work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
PY

if [[ "${PREP_ONLY:-0}" == "1" ]]; then
  echo "PREP_ONLY=1; prepared configs and manifest only."
  exit 0
fi

run_one() {
  local ca_tag="$1"
  local cfg="$2"
  local rounds="$3"
  shift 3
  local tag="e63_${ca_tag}_official_unresolved13_round_sensitivity_r${rounds}_${RUN_STAMP}"
  local log_path="${LOG_DIR}/${tag}.log"
  echo "===== START ca=${ca_tag} rounds=${rounds} $(date '+%F %T %Z') =====" | tee -a "${WORK_DIR}/orchestrator.log"
  set +e
  "${PYTHON_BIN}" scripts/run_ca_rewind_loop.py \
    --config "${cfg}" \
    --traj-dir "${TRAJ_DIR}" \
    --task-file "${TASK_FILE}" \
    --skills-dir experiments/final_3layer/data/skills \
    --memory-dir "${WORK_DIR}/memory/${ca_tag}_r${rounds}" \
    --library data/skills/library.json \
    --locator direct_llm_v2 \
    --max-rounds "${rounds}" \
    --swebench-only \
    --exp-tag "${tag}" \
    "$@" 2>&1 | tee -a "${log_path}"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "===== END ca=${ca_tag} rounds=${rounds} rc=${rc} $(date '+%F %T %Z') =====" | tee -a "${WORK_DIR}/orchestrator.log"
  return "${rc}"
}

for rounds in 1 3 5; do
  run_one "qwen36_ca" "${CONFIG_DIR}/qwen_8010_ca.yaml" "${rounds}"
done

for rounds in 1 3 5; do
  run_one "deepseek_ca" "${CONFIG_DIR}/deepseek_ca_qwen_act_8010.yaml" "${rounds}" --no-thinking
done
