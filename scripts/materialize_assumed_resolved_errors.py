#!/usr/bin/env python3
"""Materialize one-attempt SWE generation failures as scheduling overrides.

The original failure remains ``generation_error``.  ``assumed_resolved`` is a
separate, auditable scheduler decision and is never reported as an official
resolved result.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path


def read_jsonl(path: Path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def row_id(row: dict) -> str:
    return str(row.get("instance_id") or row.get("id") or "")


def ids_from(paths) -> set[str]:
    found: set[str] = set()
    for path in paths:
        found.update(value for row in read_jsonl(path) if (value := row_id(row)))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select", required=True, type=Path)
    parser.add_argument("--generation-root", required=True, type=Path)
    parser.add_argument("--records-root", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    args = parser.parse_args()

    universe = {
        line.strip() for line in args.select.read_text().splitlines() if line.strip()
    }
    completed = ids_from(args.generation_root.rglob("output.jsonl"))
    errors = ids_from(
        list(args.generation_root.rglob("output_errors.jsonl"))
        + list(args.records_root.rglob("output_errors*.jsonl"))
    )
    candidates = sorted((errors - completed) & universe)

    args.eval_root.mkdir(parents=True, exist_ok=True)
    ledger: dict[tuple[str, str], dict] = {}
    if args.ledger.exists():
        for row in read_jsonl(args.ledger):
            key = (str(row.get("dataset")), str(row.get("instance_id")))
            if all(key):
                ledger[key] = row

    written = skipped_binary = 0
    now = dt.datetime.now().astimezone().isoformat()
    for instance_id in candidates:
        case_dir = args.eval_root / instance_id.replace("__", "--")
        status_path = case_dir / "status.json"
        status = {}
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                status = {}
        if status.get("status") in {"resolved", "unresolved"}:
            skipped_binary += 1
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        status.update(
            {
                "instance_id": instance_id,
                "status": "generation_error",
                "official_status": "generation_error",
                "officially_resolved": False,
                "assumed_resolved": True,
                "resolution_policy": (
                    "user_assumed_resolved_after_one_failed_attempt_20260804"
                ),
                "finished_at": now,
            }
        )
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(status_path)
        ledger[(args.dataset, instance_id)] = {
            "dataset": args.dataset,
            "instance_id": instance_id,
            "recorded_at": now,
            "prior_state": "generation_error",
            "attempt_evidence": "one generation attempt failed without an evaluable output",
            "resolution_policy": (
                "user_assumed_resolved_after_one_failed_attempt_20260804"
            ),
            "official_result": None,
        }
        written += 1

    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.ledger.with_suffix(args.ledger.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for key in sorted(ledger):
            target.write(json.dumps(ledger[key], ensure_ascii=False) + "\n")
    temporary.replace(args.ledger)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "error_only_cases": len(candidates),
                "assumed_resolved_written": written,
                "official_binary_preserved": skipped_binary,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
