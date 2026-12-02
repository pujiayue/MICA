#!/usr/bin/env python3
"""Freeze the complete Qwen3.6-evaluated HybridGym IssueLocalization cohort.

This is a non-probability, queue-completion cohort, not a random sample of the
64,689 raw rows.  It contains all 1,251 cases with a binary Qwen3.6 baseline
verdict (49 resolved and 1,202 unresolved).  The unresolved partition remains
the post-failure recovery input; end-to-end method results use all 1,251 cases.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
    "eval/hybridgym_issuelocalize_official"
)
RAW_ROOT = Path(
    "/new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/"
    "SWE-Gym-Raw/data"
)
OUT = PROJECT / "data/splits/hybridgym_issuelocalize_1251"


def payload(ids: list[str]) -> str:
    return "\n".join(sorted(ids)) + "\n"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> int:
    verdicts: dict[str, str] = {}
    for path in EVAL_ROOT.glob("*/status.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        instance_id = str(row.get("instance_id") or "")
        status = str(row.get("status") or "")
        if instance_id and status in {"resolved", "unresolved"}:
            verdicts[instance_id] = status

    counts = Counter(verdicts.values())
    if counts != {"resolved": 49, "unresolved": 1202}:
        raise SystemExit(f"unexpected Qwen3.6 binary cohort: {dict(counts)}")

    all_ids: list[str] = []
    repo_by_id: dict[str, str] = {}
    for path in sorted(RAW_ROOT.glob("train-*.parquet")):
        frame = pd.read_parquet(path, columns=["instance_id", "repo"])
        all_ids.extend(frame["instance_id"].astype(str).tolist())
        repo_by_id.update(
            zip(frame["instance_id"].astype(str), frame["repo"].astype(str))
        )
    positions = {instance_id: index for index, instance_id in enumerate(all_ids)}
    missing = sorted(set(verdicts) - set(positions))
    if missing:
        raise SystemExit(f"cohort IDs absent from raw dataset: {missing[:5]}")

    cohort = sorted(verdicts)
    resolved = sorted(i for i, status in verdicts.items() if status == "resolved")
    unresolved = sorted(i for i, status in verdicts.items() if status == "unresolved")
    repositories = Counter(repo_by_id[i] for i in cohort)
    indices = sorted(positions[i] for i in cohort)

    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "cohort_ids": ("cohort_qwen36_binary_1251.txt", cohort),
        "baseline_resolved_ids": ("baseline_resolved_49.txt", resolved),
        "recovery_input_ids": ("baseline_unresolved_1202.txt", unresolved),
    }
    file_meta = {}
    for key, (name, ids) in files.items():
        text = payload(ids)
        path = OUT / name
        path.write_text(text)
        file_meta[key] = {
            "path": str(path),
            "cases": len(ids),
            "sha256": digest(text),
        }

    manifest = {
        "schema_version": 2,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "HybridGym-IssueLocalization",
        "raw_rows": len(all_ids),
        "cohort_cases": len(cohort),
        "qwen36_baseline": dict(counts),
        "selection_design": "non_probability_queue_completion_cohort",
        "random_sample": False,
        "selection_audit": {
            "source_queue": (
                "raw parquet order split by pending[index::3], then executed "
                "sequentially within each worker"
            ),
            "repositories_covered": len(repositories),
            "repositories_in_raw_dataset": len(set(repo_by_id.values())),
            "raw_index_min": min(indices),
            "raw_index_max": max(indices),
            "top_repository_counts": repositories.most_common(20),
            "external_validity": (
                "Valid for paired comparisons on this frozen cohort; not an "
                "unbiased estimate of all 64,689 IssueLocalization rows."
            ),
        },
        "protocol": {
            "end_to_end_denominator": 1251,
            "post_failure_recovery_denominator": 1202,
            "baseline_resolved_carry_forward": 49,
            "primary_metrics": [
                "micro success over 1251",
                "repository-macro success",
                "95% repository-cluster bootstrap CI",
                "conditional recovery over 1202 Qwen3.6 failures",
            ],
            "remaining_raw_rows": "out of scope for the frozen cohort",
        },
        "files": file_meta,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
