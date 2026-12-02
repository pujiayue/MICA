#!/usr/bin/env python3
"""Merge disjoint rewind ledgers after fail-closed outcome validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(path: Path) -> list[str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        value = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not isinstance(value, list):
        raise ValueError("task selection is not a list")
    result = [str(item) for item in value]
    if not result or len(result) != len(set(result)):
        raise ValueError("task selection must be nonempty and unique")
    return result


def latest(path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id:
            result[task_id] = row
    return result


def valid(row: dict) -> bool:
    if row.get("ca_analysis_failed"):
        return False
    if str(row.get("final_failure_reason") or "").lower() in {
        "infrastructure", "empty_patch_retry_required",
    }:
        return False
    if row.get("localization_result") and not row.get("localization_immutable_digest"):
        return False
    if any(
        str(item.get("reflection_reason") or "").lower() == "infrastructure"
        for item in row.get("rounds") or [] if isinstance(item, dict)
    ):
        return False
    # Rewind ledgers store the actual patch in the generated trajectory, not in
    # the top-level result row.  A semantic/capability terminal row is usable
    # only when at least one replay round produced a real code change.
    for item in reversed(row.get("rounds") or []):
        if not isinstance(item, dict):
            continue
        raw = str(item.get("new_trajectory_path") or "")
        if not raw or raw == "(dry-run)":
            continue
        path = Path(raw)
        if not path.is_file():
            continue
        patch = ""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("record_type") == "finish":
                patch = str(record.get("final_patch") or "")
        if patch.strip():
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", type=Path, required=True)
    parser.add_argument("--source", action="append", required=True,
                        help="NAME=/absolute/results.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    ids = read_ids(args.task_ids)
    sources: dict[str, Path] = {}
    for raw in args.source:
        name, separator, path = raw.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"invalid source: {raw}")
        sources[name] = Path(path)
    ledgers = {name: latest(path) for name, path in sources.items()}
    selected: dict[str, tuple[str, dict]] = {}
    for task_id in ids:
        choices = [
            (name, rows[task_id]) for name, rows in ledgers.items()
            if task_id in rows and valid(rows[task_id])
        ]
        if len(choices) > 1:
            raise RuntimeError(f"duplicate valid outcomes for {task_id}: {[x[0] for x in choices]}")
        if choices:
            selected[task_id] = choices[0]
    missing = [task_id for task_id in ids if task_id not in selected]
    if missing:
        raise RuntimeError(f"incomplete shards: {len(missing)} missing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp.{os.getpid()}")
    temporary.write_text("".join(
        json.dumps(selected[task_id][1], ensure_ascii=False) + "\n"
        for task_id in ids
    ), encoding="utf-8")
    os.replace(temporary, args.output)
    manifest = {
        "schema_version": 1,
        "method": args.method,
        "task_count": len(ids),
        "selection_policy": "exactly_one_valid_nonempty-gated_outcome_per_task",
        "source_counts": {
            name: sum(selected[item][0] == name for item in ids) for name in sources
        },
        "sources": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in sources.items()
        },
        "output": {"path": str(args.output), "sha256": digest(args.output)},
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
