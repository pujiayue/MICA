#!/usr/bin/env bash
set -uo pipefail

cd /new_disk1/jiayue_pu_data/code_ready || exit 1

export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CONFIG="experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
TRAJ_DIR="data/trajectories/official_qwen36_unresolved_13_round_ablation_20260719"
TASK_FILE="data/evaluation/qwen36_baseline_unresolved_13_for_ca_round_ablation_20260719_task.json"
SKILLS_DIR="experiments/final_3layer/data/skills"
LIBRARY="data/skills/library.json"
LOG_DIR="logs/ca_round_ablation_20260719"
SUMMARY_OUT="data/evaluation/ca_rewind_round_ablation_20260719_summary.jsonl"

mkdir -p "$LOG_DIR"
: > "$SUMMARY_OUT"

for ROUND in 1 3 5; do
  TAG="e63_qwen_official_unresolved13_round_ablation_r${ROUND}_20260719"
  MEMORY_DIR="experiments/final_3layer/data/memory/qwen_official_unresolved13_round_ablation_r${ROUND}_20260719"
  LOG_FILE="${LOG_DIR}/r${ROUND}_$(date +%Y%m%d_%H%M%S).log"

  echo "[$(date '+%F %T')] START round=${ROUND} tag=${TAG}" | tee -a "$LOG_FILE"
  python scripts/run_ca_rewind_loop.py \
    --config "$CONFIG" \
    --traj-dir "$TRAJ_DIR" \
    --task-file "$TASK_FILE" \
    --skills-dir "$SKILLS_DIR" \
    --memory-dir "$MEMORY_DIR" \
    --library "$LIBRARY" \
    --locator direct_llm_v2 \
    --max-rounds "$ROUND" \
    --swebench-only \
    --exp-tag "$TAG" 2>&1 | tee -a "$LOG_FILE"
  RC=${PIPESTATUS[0]}
  echo "[$(date '+%F %T')] END round=${ROUND} rc=${RC}" | tee -a "$LOG_FILE"

  python - "$ROUND" "$TAG" "$RC" "$LOG_FILE" "$SUMMARY_OUT" <<'PY'
import json
import sys
from pathlib import Path

rounds = int(sys.argv[1])
tag = sys.argv[2]
rc = int(sys.argv[3])
log_file = sys.argv[4]
summary_out = Path(sys.argv[5])

eval_root = Path("data/evaluation")
candidates = sorted(eval_root.glob(f"ca_rewind_{tag}_*/summary.json"), key=lambda p: p.stat().st_mtime)
record = {
    "max_rounds": rounds,
    "exp_tag": tag,
    "returncode": rc,
    "log_file": log_file,
    "summary_path": None,
    "results_path": None,
    "n_total": None,
    "n_success": None,
    "n_ca_failed": None,
    "success_rate": None,
    "case_results": [],
}
if candidates:
    summary_path = candidates[-1]
    result_dir = summary_path.parent
    summary = json.loads(summary_path.read_text())
    record.update({
        "summary_path": str(summary_path),
        "results_path": str(result_dir / "results.jsonl"),
        "n_total": summary.get("n_total"),
        "n_success": summary.get("n_success"),
        "n_ca_failed": summary.get("n_ca_failed"),
        "success_rate": summary.get("success_rate"),
    })
    results_path = result_dir / "results.jsonl"
    if results_path.exists():
        for line in results_path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            record["case_results"].append({
                "task_id": row.get("task_id"),
                "final_success": row.get("final_success"),
                "final_failure_reason": row.get("final_failure_reason"),
                "rounds_used": len(row.get("rounds", [])),
                "ca_analysis_failed": row.get("ca_analysis_failed"),
            })

with summary_out.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
print(json.dumps(record, indent=2, ensure_ascii=False))
PY
done

echo "[$(date '+%F %T')] ALL_DONE summary=${SUMMARY_OUT}"
