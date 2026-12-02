#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    result = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict) and value.get("task_id"):
            result.append(value)
    return result


def valid(value: dict) -> bool:
    if value.get("ca_analysis_failed"):
        return False
    if str(value.get("final_failure_reason") or "").lower() == "infrastructure":
        return False
    for item in value.get("rounds") or []:
        if isinstance(item, dict) and str(
            item.get("reflection_reason") or ""
        ).lower() == "infrastructure":
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-order", type=Path, required=True)
    parser.add_argument("--main-results", type=Path, required=True)
    parser.add_argument("--shard-results", type=Path, action="append", default=[])
    args = parser.parse_args()

    order = [str(item) for item in json.loads(args.task_order.read_text())]
    latest = {str(item["task_id"]): item for item in rows(args.main_results)}
    merged = 0
    for shard in args.shard_results:
        shard_latest = {str(item["task_id"]): item for item in rows(shard)}
        for task_id, value in shard_latest.items():
            if valid(value):
                previous = latest.get(task_id)
                if previous != value:
                    latest[task_id] = value
                    merged += 1

    ordered_ids = [task_id for task_id in order if task_id in latest]
    ordered_ids.extend(sorted(set(latest) - set(ordered_ids)))
    args.main_results.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.main_results.with_name(
        f".{args.main_results.name}.{os.getpid()}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        for task_id in ordered_ids:
            handle.write(json.dumps(latest[task_id], ensure_ascii=False) + "\n")
    os.replace(temporary, args.main_results)
    print(json.dumps({"merged": merged, "main_rows": len(latest)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
