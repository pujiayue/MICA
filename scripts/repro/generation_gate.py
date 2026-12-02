#!/usr/bin/env python3
"""Sanitize generation journals before evaluation.

Only structurally valid, error-free rows are emitted to ``ready``.  Empty
patches are deliberately valid and must be evaluated as unresolved.  Missing
IDs and retryable infrastructure failures go to ``retry``; deterministic or
malformed generations go to ``quarantine``.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


INFRA_TERMS = (
    "timeout", "timed out", "connection", "docker", "daemon", "socket",
    "network", "temporary failure", "no space left", "enospc", "i/o error",
    "502", "503", "504", "rate limit", "service unavailable",
)


def identity(row: dict[str, Any]) -> str:
    return str(row.get("instance_id") or row.get("task_id") or row.get("id") or "")


def is_valid(row: dict[str, Any]) -> bool:
    if row.get("error"):
        return False
    # SWE output may legitimately have model_patch == "".  GAIA output is
    # represented by history/test_result/final_answer instead.
    return bool(
        identity(row)
        and any(key in row for key in ("model_patch", "history", "test_result", "final_answer"))
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--input-glob", action="append", required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--retry", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    selected = [line.strip() for line in args.select.read_text().splitlines() if line.strip()]
    allowed = set(selected)
    latest: dict[str, dict[str, Any]] = {}
    retry: dict[str, dict[str, Any]] = {}
    quarantine: list[dict[str, Any]] = []
    corrupt = 0
    for pattern in args.input_glob:
        for name in sorted(glob.glob(pattern, recursive=True)):
            for number, line in enumerate(Path(name).read_text(errors="replace").splitlines(), 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    corrupt += 1
                    quarantine.append({"source": name, "line": number, "reason": str(exc)})
                    continue
                task_id = identity(row)
                if not task_id or task_id not in allowed:
                    quarantine.append({"source": name, "line": number, "reason": "unknown_id", "row": row})
                elif is_valid(row):
                    latest[task_id] = row
                    retry.pop(task_id, None)
                else:
                    error = str(row.get("error") or "invalid generation structure")
                    record = {"instance_id": task_id, "reason": error, "source": name}
                    if any(term in error.lower() for term in INFRA_TERMS):
                        retry[task_id] = record
                    else:
                        quarantine.append({**record, "row": row})

    for task_id in selected:
        if task_id not in latest and task_id not in retry:
            retry[task_id] = {"instance_id": task_id, "reason": "missing_generation"}
    ready_rows = [latest[task_id] for task_id in selected if task_id in latest]
    retry_rows = [retry[task_id] for task_id in selected if task_id in retry and task_id not in latest]
    write_jsonl(args.ready, ready_rows)
    write_jsonl(args.retry, retry_rows)
    write_jsonl(args.quarantine, quarantine)
    summary = {
        "selected": len(selected),
        "ready": len(ready_rows),
        "retry": len(retry_rows),
        "quarantine": len(quarantine),
        "corrupt_json": corrupt,
        "complete": len(ready_rows) == len(selected),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0 if summary["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
