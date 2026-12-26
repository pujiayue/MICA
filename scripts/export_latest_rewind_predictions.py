#!/usr/bin/env python3
"""Export a stable CA/feedback rewind result ledger as SWE-bench predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        return [str(value) for value in json.loads(path.read_text())]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def final_patch(path: Path) -> str:
    if not path.is_file():
        return ""
    patch = ""
    for row in read_jsonl(path):
        if row.get("record_type") == "finish":
            patch = str(row.get("final_patch") or "")
    return patch


def is_terminal_result(row: dict[str, Any]) -> bool:
    attempted_rewind = any(
        str(round_row.get("new_trajectory_path") or "") not in {"", "(dry-run)"}
        for round_row in row.get("rounds") or []
    )
    return not row.get("error") or attempted_rewind


def resolve_path(raw: str, project: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    candidates = [project / path, Path.cwd() / path]
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--task-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--require-nonempty-patches",
        action="store_true",
        help="Fail closed instead of exporting when any selected task has no patch.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    ids = read_ids(args.task_ids)
    result_rows = read_jsonl(args.results)
    by_task: dict[str, dict[str, Any]] = {}
    for row in result_rows:
        task_id = str(row.get("task_id") or "")
        if task_id and is_terminal_result(row):
            by_task[task_id] = row

    predictions: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for task_id in ids:
        row = by_task.get(task_id)
        patch = ""
        source = "empty_not_generated"
        source_path = ""
        if row is not None:
            source = "empty_no_final_patch"
            for round_row in reversed(row.get("rounds") or []):
                raw_path = str(round_row.get("new_trajectory_path") or "")
                if not raw_path or raw_path == "(dry-run)":
                    continue
                path = resolve_path(raw_path, args.project_root)
                candidate = final_patch(path)
                if candidate.strip():
                    patch = candidate
                    source = "rewind_trajectory"
                    source_path = str(path)
                    break
        predictions.append(
            {
                "instance_id": task_id,
                "model_patch": patch,
                "model_name_or_path": args.model_name,
            }
        )
        audit.append(
            {
                "instance_id": task_id,
                "result_present": row is not None,
                "local_final_success": bool(row and row.get("final_success")),
                "source": source,
                "source_path": source_path,
                "patch_chars": len(patch),
            }
        )

    empty_count = sum(not row["model_patch"].strip() for row in predictions)
    if args.require_nonempty_patches and empty_count:
        print(
            json.dumps(
                {
                    "error": "empty_patch_gate_failed",
                    "tasks": len(ids),
                    "empty_patches": empty_count,
                    "model_name": args.model_name,
                },
                ensure_ascii=False,
            )
        )
        return 4

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in predictions) + "\n"
    )
    args.manifest.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in audit) + "\n"
    )
    print(
        json.dumps(
            {
                "tasks": len(ids),
                "results": len(by_task),
                "nonempty_patches": len(predictions) - empty_count,
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0 if set(ids).issubset(by_task) else 3


if __name__ == "__main__":
    raise SystemExit(main())
