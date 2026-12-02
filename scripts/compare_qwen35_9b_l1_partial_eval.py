#!/usr/bin/env python3
"""Compare partial official Qwen9B L1 results against paired pure methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_root", type=Path)
    args = parser.parse_args()
    root = args.snapshot_root
    overview = json.loads((root / "overview.json").read_text())
    report: dict[str, dict] = {}
    for backend, info in overview["arms"].items():
        pinned = {
            row["instance_id"]: row
            for row in (
                json.loads(line)
                for line in (root / backend / "pinned_cases.jsonl").read_text().splitlines()
            )
        }
        status_dir = Path(info["eval_root"]) / "models" / info["model"] / "status"
        statuses: dict[str, str] = {}
        if status_dir.is_dir():
            for path in status_dir.glob("*.json"):
                if path.stem in pinned:
                    statuses[path.stem] = str(json.loads(path.read_text()).get("status") or "")
        cells = {
            "retained": [], "regressed": [], "new_recovery": [],
            "still_unresolved": [], "eval_error": [], "pending": [],
        }
        for task_id, row in pinned.items():
            result = statuses.get(task_id)
            pure = row["pure_status"]
            if result in {None, "pending", "running", ""}:
                cells["pending"].append(task_id)
            elif result == "eval_error":
                cells["eval_error"].append(task_id)
            elif pure == "resolved" and result == "resolved":
                cells["retained"].append(task_id)
            elif pure == "resolved" and result == "unresolved":
                cells["regressed"].append(task_id)
            elif pure == "unresolved" and result == "resolved":
                cells["new_recovery"].append(task_id)
            elif pure == "unresolved" and result == "unresolved":
                cells["still_unresolved"].append(task_id)
            else:
                raise RuntimeError(f"unexpected status: {backend} {task_id} {result}")
        report[backend] = {
            "snapshot_valid_generated": len(pinned),
            "official_binary": sum(len(cells[key]) for key in (
                "retained", "regressed", "new_recovery", "still_unresolved"
            )),
            "pure_resolved_in_snapshot": sum(
                row["pure_status"] == "resolved" for row in pinned.values()
            ),
            "l1_resolved_so_far": len(cells["retained"]) + len(cells["new_recovery"]),
            "net_gain_so_far_on_evaluated_cases": len(cells["new_recovery"]) - len(cells["regressed"]),
            **{key: len(value) for key, value in cells.items()},
            "case_ids": cells,
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
