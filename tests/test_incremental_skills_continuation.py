import argparse
import json
from pathlib import Path

import pytest

from scripts.seed_incremental_skills_continuation import seed


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def _args(tmp_path: Path, train: list[str], current_resolved: list[str]):
    legacy = tmp_path / "legacy"
    destination = tmp_path / "destination"
    train_ids = tmp_path / "train.txt"
    test_ids = tmp_path / "test.txt"
    _write_text(train_ids, "\n".join(train) + "\n")
    _write_text(test_ids, "held-out\n")
    _write_json(legacy / "work/resolved_tasks.json", ["old-success"])
    _write_json(legacy / "work/unresolved_tasks.json", ["old-failure"])
    _write_text(
        legacy / "work/resolved_trajectories/old-success_source.jsonl", "{}\n"
    )
    _write_text(legacy / "work/trajectories/old-failure_source.jsonl", "{}\n")
    _write_text(
        legacy / "work/training_results/results.jsonl",
        json.dumps(
            {
                "task_id": "old-failure",
                "final_success": False,
                "validation_protocol": "official_instance_image_v1",
            }
        )
        + "\n",
    )
    (legacy / "memory").mkdir(parents=True)
    (legacy / "skills").mkdir(parents=True)
    _write_json(destination / "work/resolved_tasks.json", current_resolved)
    _write_json(destination / "work/unresolved_tasks.json", [])
    return argparse.Namespace(
        legacy_root=legacy,
        destination_root=destination,
        dataset="swe_lite",
        train_ids=train_ids,
        test_ids=test_ids,
    )


def test_legacy_branches_cover_current_exporter_omissions(tmp_path):
    args = _args(
        tmp_path,
        train=["old-success", "old-failure"],
        current_resolved=["old-success"],
    )
    report = seed(args)
    assert report["train_count"] == 2
    assert report["current_supervision_covered_cases"] == 1
    assert report["never_trained_cases"] == 0
    assert report["prior_semantic_failure_ids"] == ["old-failure"]
    assert json.loads(
        (args.destination_root / "work/unresolved_tasks.json").read_text()
    ) == ["old-failure"]


def test_never_trained_case_still_requires_current_supervision(tmp_path):
    args = _args(
        tmp_path,
        train=["old-success", "old-failure", "new-case"],
        current_resolved=["old-success"],
    )
    with pytest.raises(ValueError, match="never-trained.*new-case"):
        seed(args)


def test_rerun_preserves_validator_repaired_memory_provenance(tmp_path):
    args = _args(
        tmp_path,
        train=["old-success", "old-failure"],
        current_resolved=["old-success"],
    )
    legacy_memory = {
        "trajectory_id": "trajectory-1",
        "task_id": "old-success",
        "success": True,
        "key_steps": ["inspect"],
        "provenance": {"task_id": "old-success", "source_trajectory_path": "old.jsonl"},
    }
    _write_json(args.legacy_root / "memory/trajectory-1.json", legacy_memory)
    evidence = args.destination_root / "work/resolved_trajectories/repaired.jsonl"
    _write_text(evidence, "repaired evidence\n")
    import hashlib

    repaired = dict(legacy_memory)
    repaired["provenance"] = {
        "task_id": "old-success",
        "source_trajectory_path": "work/resolved_trajectories/repaired.jsonl",
        "source_trajectory_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
    }
    _write_json(args.destination_root / "memory/trajectory-1.json", repaired)

    seed(args)

    assert json.loads(
        (args.destination_root / "memory/trajectory-1.json").read_text()
    ) == repaired
