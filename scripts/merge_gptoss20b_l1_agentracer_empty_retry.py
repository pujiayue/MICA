#!/usr/bin/env python3
"""Replace frozen empty-patch L1-AgentTracer rows with one audited retry."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


BASE = Path(
    "/root/data/mica_experiments/"
    "yingboyun_gptoss20b_paired_feedback_20260915"
)
ATTEMPT = BASE / "l1_agentracer_empty_patch_retry/attempt1"
TASKS = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/"
    "gptoss20b/frozen/test_unresolved.json"
)
EMPTY_TASKS = ATTEMPT / "empty_task_ids.json"
ORIGINAL = BASE / "l1_agentracer/generation/results.jsonl"
RETRIES = {
    "lane0": ATTEMPT / "lane0/generation/results.jsonl",
    "lane1": ATTEMPT / "lane1/generation/results.jsonl",
}
OUTPUT = ATTEMPT / "merged/generation/results.jsonl"
MANIFEST = ATTEMPT / "merged/MERGE_MANIFEST.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = row.get("task_id")
        if task_id:
            rows[str(task_id)] = row
    return rows


def valid(row: dict) -> bool:
    return (
        not row.get("ca_analysis_failed")
        and str(row.get("final_failure_reason") or "").lower()
        not in {"infrastructure", "empty_patch_retry_required"}
    )


def main() -> None:
    expected = json.loads(TASKS.read_text(encoding="utf-8"))
    retry_ids = json.loads(EMPTY_TASKS.read_text(encoding="utf-8"))
    retry_set = set(retry_ids)
    assert len(expected) == 106 and len(expected) == len(set(expected))
    assert len(retry_ids) == 51 and len(retry_ids) == len(retry_set)
    assert retry_set.issubset(expected)

    original = latest_rows(ORIGINAL)
    if not set(expected).issubset(original):
        raise RuntimeError("original L1-AgentTracer ledger is incomplete")
    retry_ledgers = {name: latest_rows(path) for name, path in RETRIES.items()}

    replacements: dict[str, tuple[str, dict]] = {}
    for task_id in retry_ids:
        choices = [
            (name, rows[task_id])
            for name, rows in retry_ledgers.items()
            if task_id in rows and valid(rows[task_id])
        ]
        if len(choices) > 1:
            raise RuntimeError(
                f"multiple valid retry outcomes for {task_id}: "
                f"{[name for name, _ in choices]}"
            )
        if choices:
            replacements[task_id] = choices[0]
    missing = [task_id for task_id in retry_ids if task_id not in replacements]
    if missing:
        raise RuntimeError(f"retry ledger incomplete: {len(missing)} missing: {missing}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_name(f".{OUTPUT.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for task_id in expected:
            row = replacements[task_id][1] if task_id in retry_set else original[task_id]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(OUTPUT)

    payload = {
        "schema_version": 1,
        "method": "L1-AgentTracer",
        "policy": "one_predeclared_retry_for_original_empty_patch_cases",
        "task_count": len(expected),
        "replaced_task_count": len(retry_ids),
        "retry_source_counts": {
            name: sum(source == name for source, _ in replacements.values())
            for name in RETRIES
        },
        "original": {"path": str(ORIGINAL), "sha256": digest(ORIGINAL)},
        "empty_tasks": {"path": str(EMPTY_TASKS), "sha256": digest(EMPTY_TASKS)},
        "retry_sources": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in RETRIES.items()
        },
        "output": {"path": str(OUTPUT), "sha256": digest(OUTPUT)},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
