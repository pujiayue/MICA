#!/usr/bin/env python3
"""Merge the preserved main L1-LLMJudge ledger with disjoint tail shards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


BASE = Path(
    "/root/data/mica_experiments/"
    "yingboyun_gptoss20b_paired_feedback_20260915"
)
TASKS = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/"
    "gptoss20b/frozen/test_unresolved.json"
)
SOURCES = {
    "main": BASE / "l1_llmjudge/generation/results.jsonl",
    "lane0": BASE / "l1_llmjudge_shards/lane0/generation/results.jsonl",
    "lane1": BASE / "l1_llmjudge_shards/lane1/generation/results.jsonl",
}
OUTPUT = BASE / "l1_llmjudge_merged/generation/results.jsonl"
SUMMARY = BASE / "l1_llmjudge_merged/MERGE_MANIFEST.json"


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
        and row.get("final_failure_reason")
        not in {"infrastructure", "empty_patch_retry_required"}
    )


def main() -> None:
    expected = json.loads(TASKS.read_text(encoding="utf-8"))
    assert len(expected) == 106 and len(expected) == len(set(expected))
    ledgers = {name: latest_rows(path) for name, path in SOURCES.items()}
    selected: dict[str, tuple[str, dict]] = {}

    for task_id in expected:
        choices = [
            (name, rows[task_id])
            for name, rows in ledgers.items()
            if task_id in rows and valid(rows[task_id])
        ]
        if len(choices) > 1:
            raise RuntimeError(f"multiple valid outcomes for {task_id}: {[x[0] for x in choices]}")
        if choices:
            selected[task_id] = choices[0]

    missing = [task_id for task_id in expected if task_id not in selected]
    if missing:
        raise RuntimeError(f"merged ledger incomplete: {len(missing)} missing: {missing}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(f".tmp.{Path('/proc/self').resolve().name}")
    with tmp.open("w", encoding="utf-8") as handle:
        for task_id in expected:
            handle.write(json.dumps(selected[task_id][1], ensure_ascii=False) + "\n")
    tmp.replace(OUTPUT)

    source_counts = {
        name: sum(selected[task_id][0] == name for task_id in expected)
        for name in SOURCES
    }
    manifest = {
        "schema_version": 1,
        "method": "L1-LLMJudge",
        "task_count": len(expected),
        "selection_policy": "exactly_one_valid_outcome_per_frozen_task_id",
        "source_counts": source_counts,
        "sources": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in SOURCES.items()
        },
        "output": {"path": str(OUTPUT), "sha256": digest(OUTPUT)},
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
