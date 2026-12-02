"""
build_pseudo_labels.py — Convert CA eval output to pseudo-labeled format for evolve.

Reads CA eval JSONL (predicted_step_id + predicted_error_type) and writes a
train_labeled.jsonl-compatible file for use with run_critical_pipeline --mode evolve.

Usage:
  python scripts/build_pseudo_labels.py \
    --eval-output data/evaluation/critical_pipeline_eval_TIMESTAMP.jsonl \
    --output data/labeled/test_pseudo_labeled.jsonl \
    --min-confidence 0.7
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-output", required=True, help="CA eval JSONL output file")
    p.add_argument("--output", default="data/labeled/test_pseudo_labeled.jsonl")
    p.add_argument("--min-confidence", type=float, default=0.6,
                   help="Min confidence to include (default 0.6)")
    args = p.parse_args()

    rows = []
    skipped = 0
    with open(args.eval_output) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                skipped += 1
                continue
            conf = float(obj.get("confidence", 0))
            if conf < args.min_confidence:
                skipped += 1
                continue
            # Map CA eval fields → train_labeled fields
            rows.append({
                "trajectory_id": obj["trajectory_id"],
                "task_id": obj["task_id"],
                "error_step_id": obj["predicted_step_id"],
                "error_step_index": "",  # not available from eval output
                "error_type": obj["predicted_error_type"],
                "exhausted": "False",
                "rounds_used": "1",
                "_pseudo_label": True,
                "_confidence": conf,
                "_skill_decision": obj.get("skill_decision", ""),
            })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"Written {len(rows)} pseudo-labels to {out} (skipped {skipped} low-confidence/error)")
    # Print error type distribution
    from collections import Counter
    dist = Counter(r["error_type"] for r in rows)
    for et, cnt in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"  {et}: {cnt}")


if __name__ == "__main__":
    main()
