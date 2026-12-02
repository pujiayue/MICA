#!/usr/bin/env python3
"""Freeze the train-first protocol requested on 2026-08-24.

SWE-bench Verified keeps a 350-case training budget and uses the frozen
Verified-Mini 50 cases as the only current test set.  The old train350 is not
reused verbatim because 35 of its IDs occur in Verified-Mini: those IDs are
replaced deterministically by 35 non-mini IDs from the old frozen test150.
SWE-bench Lite retains the already-frozen 150/150 partition.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "data/splits/skills_train_mini50_protocol_20260824"
MINI50 = (
    PROJECT
    / "data/splits/verified_mini_protocol_20260801/mini50_all_frozen.txt"
)
OLD_FROZEN = PROJECT / "data/splits/frozen_four_dataset_protocol_20260816"


def _task_ids(path: Path) -> list[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    values = [str(row["instance_id"]) for row in rows]
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate task IDs in {path}")
    return values


def _read_ids(path: Path) -> list[str]:
    values = [value.strip() for value in path.read_text().splitlines() if value.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate task IDs in {path}")
    return values


def _canonical(values: list[str]) -> bytes:
    return ("\n".join(values) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _freeze(name: str, values: list[str]) -> dict:
    data = _canonical(values)
    path = OUTPUT / f"{name}.txt"
    path.write_bytes(data)
    return {"path": str(path.resolve()), "count": len(values), "sha256": _sha(data)}


def _partition(name: str, all_ids: list[str], train: list[str], test: list[str]) -> dict:
    all_set, train_set, test_set = set(all_ids), set(train), set(test)
    if train_set & test_set:
        raise ValueError(f"{name}: train/test overlap: {sorted(train_set & test_set)}")
    if not (train_set | test_set) <= all_set:
        missing = sorted(all_set - (train_set | test_set))
        extra = sorted((train_set | test_set) - all_set)
        raise ValueError(f"{name}: partition mismatch missing={missing} extra={extra}")
    unused = [value for value in all_ids if value not in train_set | test_set]
    return {
        "all_count": len(all_ids),
        "train": _freeze(f"{name}_train{len(train)}", train),
        "test": _freeze(f"{name}_test{len(test)}", test),
        "train_test_overlap": 0,
        "unused_count": len(unused),
        "unused_ids_sha256": _sha(_canonical(unused)),
        "coverage_complete": not unused,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    verified_all = _task_ids(PROJECT / "data/swebench_verified_tasks.json")
    verified_test = _read_ids(MINI50)
    verified_test_set = set(verified_test)
    if not verified_test_set <= set(verified_all):
        raise ValueError("Verified-Mini contains IDs outside SWE-bench Verified")
    old_verified_train = _read_ids(OLD_FROZEN / "swe_verified_train350.txt")
    old_verified_test = _read_ids(OLD_FROZEN / "swe_verified_test150.txt")
    retained = [value for value in old_verified_train if value not in verified_test_set]
    removed = [value for value in old_verified_train if value in verified_test_set]
    replacement_pool = [
        value for value in old_verified_test
        if value not in verified_test_set and value not in set(retained)
    ]
    added = replacement_pool[: len(removed)]
    verified_train = retained + added
    if (len(retained), len(removed), len(added), len(verified_train)) != (315, 35, 35, 350):
        raise ValueError(
            "unexpected Verified train350 repair cardinality: "
            f"retained={len(retained)} removed={len(removed)} "
            f"added={len(added)} final={len(verified_train)}"
        )

    lite_all = _task_ids(PROJECT / "data/swebench_lite_tasks.json")
    lite_train = _read_ids(OLD_FROZEN / "swe_lite_train150.txt")
    lite_test = _read_ids(OLD_FROZEN / "swe_lite_test150.txt")

    manifest = {
        "schema_version": 1,
        "protocol_id": "skills_train_mini50_protocol_20260824",
        "frozen": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "priority": "finish_train_only_skill_induction_before_formal_mica_evaluation",
        "models": ["qwen35_9b", "qwen36_35b_a3b"],
        "datasets": {
            "swe_verified": _partition(
                "swe_verified", verified_all, verified_train, verified_test
            ),
            "swe_lite": _partition("swe_lite", lite_all, lite_train, lite_test),
        },
        "verified_train350_repair": {
            "source_protocol": "frozen_four_dataset_protocol_20260816",
            "selection_rule": (
                "retain old train350 IDs not in mini50, then append the first "
                "35 old test150 IDs that are not in mini50"
            ),
            "retained_count": len(retained),
            "removed_mini50_count": len(removed),
            "removed_mini50_ids": removed,
            "added_nonmini_count": len(added),
            "added_nonmini_ids": added,
            "final_count": len(verified_train),
            "final_mini50_overlap": len(set(verified_train) & verified_test_set),
        },
        "verified_test_policy": (
            "Only the frozen 50-case Verified-Mini set may be used for current "
            "formal evaluation; all 50 IDs are forbidden to skills training."
        ),
        "ground_truth_policy": (
            "Reference solution patches are visible only in the supervised retry "
            "pass for prior valid-but-unrecovered training cases."
        ),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
