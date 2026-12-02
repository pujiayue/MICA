#!/usr/bin/env python3
"""Require exact binary coverage before an experiment arm can complete."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BINARY = {"resolved", "unresolved"}
RETRYABLE = {"eval_error", "infrastructure_error", "pending"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    selected = [line.strip() for line in args.select.read_text().splitlines() if line.strip()]
    allowed = set(selected)
    latest: dict[str, str] = {}
    rejected = []
    for number, line in enumerate(args.status.read_text(errors="replace").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            rejected.append({"line": number, "reason": "invalid_json"})
            continue
        task_id = str(row.get("instance_id") or row.get("task_id") or "")
        status = str(row.get("status") or "")
        if task_id not in allowed or status not in BINARY | RETRYABLE:
            rejected.append({"line": number, "instance_id": task_id, "status": status})
            continue
        latest[task_id] = status
    binary = {key: value for key, value in latest.items() if value in BINARY}
    retry = [key for key in selected if latest.get(key) not in BINARY]
    manifest = {
        "schema_version": 1,
        "selected": len(selected),
        "binary": len(binary),
        "resolved": sum(value == "resolved" for value in binary.values()),
        "unresolved": sum(value == "unresolved" for value in binary.values()),
        "retry_ids": retry,
        "rejected_rows": rejected,
        "complete": len(binary) == len(selected) and not rejected,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "retry_ids"}))
    return 0 if manifest["complete"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
