#!/usr/bin/env python3
"""Freeze the leakage-free SWE-Gym trajectory pool for MICA skill induction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "mica_project"
TRAJECTORIES = (
    PROJECT / "experiments/final_3layer/data/trajectories/diverse_train"
)
PARQUET = Path(
    "/new_disk4/jiayue_pu/data_disk1/datasets/SWE-Gym/SWE-Gym/"
    "data/train-00000-of-00001.parquet"
)
OUTPUT = PROJECT / "data/splits/mica_skills_training_20260810"
TEST_MANIFESTS = (
    PROJECT / "data/splits/fullset_method_protocol_20260810/swe_verified_full500.txt",
    PROJECT / "data/splits/fullset_method_protocol_20260810/swe_lite_full300.txt",
)


def sha256_lines(values: list[str]) -> str:
    payload = "".join(f"{value}\n" for value in values).encode()
    return hashlib.sha256(payload).hexdigest()


def trajectory_state(path: Path) -> tuple[str | None, bool, int]:
    task_id: str | None = None
    failed = False
    step_count = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("record_type") == "meta":
            value = row.get("task_id")
            task_id = str(value) if value else None
        elif row.get("record_type") == "step":
            step_count += 1
        elif row.get("record_type") == "finish":
            failed = row.get("success") is False
    return task_id, failed, step_count


def main() -> int:
    if not PARQUET.is_file():
        raise FileNotFoundError(PARQUET)
    metadata_ids = {
        str(value)
        for value in pq.read_table(PARQUET, columns=["instance_id"])
        .column("instance_id")
        .to_pylist()
    }
    valid: dict[str, Path] = {}
    invalid: list[str] = []
    for path in sorted(TRAJECTORIES.glob("*.jsonl")):
        task_id, failed, step_count = trajectory_state(path)
        if task_id and failed and step_count > 0:
            valid.setdefault(task_id, path)
        else:
            invalid.append(path.name)

    missing_metadata = sorted(set(valid) - metadata_ids)
    if missing_metadata:
        raise RuntimeError(
            f"{len(missing_metadata)} training trajectories lack SWE-Gym metadata"
        )
    test_ids: set[str] = set()
    for path in TEST_MANIFESTS:
        test_ids.update(
            line.strip() for line in path.read_text().splitlines() if line.strip()
        )
    overlap = sorted(set(valid) & test_ids)
    if overlap:
        raise RuntimeError(f"train/test leakage detected: {overlap[:10]}")

    ids = sorted(valid)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "swegym_train_valid_failures_299.json").write_text(
        json.dumps(ids, indent=2) + "\n"
    )
    (OUTPUT / "swegym_train_valid_failures_299.txt").write_text(
        "".join(f"{value}\n" for value in ids)
    )
    trajectory_hash = hashlib.sha256()
    for task_id in ids:
        path = valid[task_id]
        trajectory_hash.update(task_id.encode())
        trajectory_hash.update(hashlib.sha256(path.read_bytes()).digest())
    manifest = {
        "schema_version": 1,
        "protocol": "supervised-transactional-mica-swegym-train-v3",
        "source_split": "SWE-Gym/SWE-Gym train",
        "source_trajectory_directory": str(TRAJECTORIES),
        "source_metadata_parquet": str(PARQUET),
        "trajectory_files_scanned": len(list(TRAJECTORIES.glob("*.jsonl"))),
        "valid_failed_trajectories": len(ids),
        "excluded_invalid_trajectories": invalid,
        "task_ids_sha256": sha256_lines(ids),
        "trajectory_content_sha256": trajectory_hash.hexdigest(),
        "verified_test_overlap": len(set(ids) & set(TEST_MANIFESTS[0].read_text().splitlines())),
        "lite_test_overlap": len(set(ids) & set(TEST_MANIFESTS[1].read_text().splitlines())),
        "training_contract": (
            "process every valid failed trajectory; AgentTracer-v2 locates the error; "
            "CriticalAgent proposes NOPE/UPDATE/ADD with progressive disclosure, MI "
            "paper search and contrastive memory; persist analysis and the single "
            "feedback-summary skill only after verified Act recovery; at most 3 rounds"
        ),
        "act_max_iterations_per_round": 500,
        "max_recovery_rounds": 3,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
