#!/usr/bin/env python3
"""Build a 300-instance SWE-bench Lite queue for OpenHands generation."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "mica_project" / "data" / "swebench_lite_tasks.json"
MANIFEST = ROOT / "mica_project" / "data" / "swebench_lite_image_manifest.tsv"
OUT_DIR = ROOT / "openhands_swebench_lite" / "runs" / "queues"


def main() -> None:
    tasks = json.loads(TASKS.read_text())
    manifest = {
        row["instance_id"]: row
        for row in csv.DictReader(MANIFEST.open(), delimiter="\t")
    }
    missing_path = ROOT / "mica_project" / "data" / "swebench_lite_missing_images.tsv"
    missing = set()
    if missing_path.exists():
        missing = {
            row["instance_id"]
            for row in csv.DictReader(missing_path.open(), delimiter="\t")
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "swebench_lite_300_queue.jsonl"
    with out.open("w") as f:
        for idx, task in enumerate(tasks):
            iid = task["instance_id"]
            row = manifest[iid]
            record = {
                "queue_index": idx,
                "instance_id": iid,
                "repo": task["repo"],
                "base_commit": task["base_commit"],
                "problem_statement": task["problem_statement"],
                "eval_image_available": iid not in missing,
                "local_eval_image": row["local_image"],
                "remote_eval_image": row["remote_image"],
                "generation_status": "pending",
                "prediction_status": "pending",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    meta = {
        "timestamp": datetime.now().isoformat(),
        "queue": str(out),
        "tasks": len(tasks),
        "eval_images_available": len(tasks) - len(missing),
        "eval_images_missing": sorted(missing),
        "note": "Generation queue remains 300; official Docker evaluation is limited by local eval-image availability unless missing images are loaded.",
    }
    meta_out = OUT_DIR / "swebench_lite_300_queue.meta.json"
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"queue: {out}")
    print(f"meta : {meta_out}")
    print(f"tasks: {len(tasks)}")
    print(f"eval images available: {len(tasks) - len(missing)}/{len(tasks)}")
    if missing:
        print("missing:")
        for iid in sorted(missing):
            print(f"  {iid}")


if __name__ == "__main__":
    main()

