#!/usr/bin/env python3
"""Merge a method arm's fresh initial verdicts with post-failure recovery verdicts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def statuses(root: Path) -> dict[str, str]:
    found = {}
    for path in root.glob("*/status.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        instance_id = str(row.get("instance_id") or "")
        status = str(row.get("status") or "")
        if instance_id and status in {"resolved", "unresolved"}:
            found[instance_id] = status
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", type=Path, required=True)
    ap.add_argument("--initial-eval", type=Path, required=True)
    ap.add_argument("--recovery-eval", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    ids = [line.strip() for line in args.select.read_text().splitlines() if line.strip()]
    initial = statuses(args.initial_eval)
    recovery = statuses(args.recovery_eval)
    rows = []
    for instance_id in ids:
        first = initial.get(instance_id)
        if first == "resolved":
            final, source = "resolved", "fresh_initial"
        elif first == "unresolved" and recovery.get(instance_id) in {"resolved", "unresolved"}:
            final, source = recovery[instance_id], "post_failure_recovery"
        else:
            continue
        rows.append({"instance_id": instance_id, "status": final, "source": source})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""))
    print(json.dumps({"binary": len(rows), "expected": len(ids), "resolved": sum(r["status"] == "resolved" for r in rows)}))
    return 0 if len(rows) == len(ids) else 3


if __name__ == "__main__":
    raise SystemExit(main())
