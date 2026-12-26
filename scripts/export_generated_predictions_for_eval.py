#!/usr/bin/env python3
"""Export deduplicated Docker output rows into official SWE-bench predictions."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-root", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--task-ids", required=True, type=Path)
    ap.add_argument("--model-name", default="Qwen3.5-9B")
    ap.add_argument("--exclude-eval-root", type=Path)
    ap.add_argument("--only-ids", type=Path)
    args = ap.parse_args()
    rows: dict[str, dict] = {}
    for path in glob.glob(str(args.generation_root / "**/output.jsonl"), recursive=True):
        for line in Path(path).read_text(errors="ignore").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = str(row.get("instance_id") or "")
            if iid:
                rows[iid] = row
    ids = sorted(rows)
    if args.only_ids:
        requested = {line.strip() for line in args.only_ids.read_text().splitlines() if line.strip()}
        ids = [iid for iid in ids if iid in requested]
    if args.exclude_eval_root:
        evaluated = set()
        for status_path in args.exclude_eval_root.glob("**/status.json"):
            try:
                status = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                continue
            iid = str(status.get("instance_id") or status_path.parent.name.replace("--", "__", 1))
            evaluated.add(iid)
        ids = [iid for iid in ids if iid not in evaluated]
    args.task_ids.parent.mkdir(parents=True, exist_ok=True)
    args.task_ids.write_text("\n".join(ids) + "\n")
    predictions = []
    for iid in ids:
        row = rows[iid]
        result = row.get("test_result") or {}
        patch = result.get("git_patch") or row.get("model_patch") or ""
        predictions.append({
            "instance_id": iid,
            "model_patch": patch,
            "model_name_or_path": args.model_name,
        })
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in predictions) + "\n"
    )
    print(json.dumps({"generated_unique": len(ids), "predictions": str(args.predictions)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
