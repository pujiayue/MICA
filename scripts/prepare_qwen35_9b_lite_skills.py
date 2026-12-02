#!/usr/bin/env python3
"""Export Qwen3.5-9B's official Lite train150 into the frozen skills layout.

This exporter never reads test trajectories or their reference patches.  The
canonical 300-case binary baseline must already be complete.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import manage_yingboyun_lite_skills_training as common
import prepare_qwen35_9b_all_unresolved as baseline

CODE = Path("/root/MICA/code_ready")
ROOT = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919")
ARTIFACT = ROOT / "skills_training/artifacts/qwen35_9b/swe_lite"
CANONICAL = Path("/root/data/mica_experiments/qwen35_9b_swe_lite_full300/current/final_baseline")
MODEL = Path("/root/data/models/Qwen3.5-9B")
SPLIT = CODE / "data/splits/skills_train_mini50_protocol_20260824"
DATASET = CODE / "integrations/openhands-benchmarks/swebench_lite_tasks_local.json"


def main() -> None:
    if not (CANONICAL / "BASELINE_OFFICIAL_COMPLETE").is_file():
        raise RuntimeError("Qwen9B canonical official baseline is not complete")
    summary = json.loads((CANONICAL / "summary.json").read_text())
    if summary.get("all_binary") is not True or summary.get("instances") != 300:
        raise RuntimeError("Qwen9B baseline is not 300/300 binary")
    train_file = SPLIT / "swe_lite_train150.txt"
    test_file = SPLIT / "swe_lite_test150.txt"
    train_ids = common.read_ids(train_file, 150)
    test_ids = common.read_ids(test_file, 150)
    if set(train_ids) & set(test_ids):
        raise RuntimeError("train/test split overlap")
    if common.sha256_file(train_file) != common.TRAIN_SHA256:
        raise RuntimeError("train split hash changed")
    if common.sha256_file(test_file) != common.TEST_SHA256:
        raise RuntimeError("test split hash changed")
    tasks = common.index_unique(json.loads(DATASET.read_text()), "instance_id", 300)
    work = ARTIFACT / "work"
    for subdir in ("resolved_trajectories", "failed_trajectories", "rewind"):
        (work / subdir).mkdir(parents=True, exist_ok=True)
    for subdir in ("memory", "skills"):
        (ARTIFACT / subdir).mkdir(parents=True, exist_ok=True)
    resolved: list[str] = []
    unresolved: list[str] = []
    evidence: list[dict] = []
    for task_id in train_ids:
        status_path = CANONICAL / "status" / f"{task_id}.json"
        status = json.loads(status_path.read_text())
        state = status.get("status")
        if state not in {"resolved", "unresolved"}:
            raise RuntimeError(f"non-binary official status: {task_id}: {state}")
        source_status = Path(str(status.get("canonical_source") or ""))
        if not source_status.is_file():
            raise RuntimeError(f"missing canonical source status: {task_id}")
        row, row_path = baseline.source_row(
            task_id, source_status, str(status.get("canonical_source_phase") or "")
        )
        prediction = {
            "instance_id": task_id,
            "model_patch": common.row_patch(row),
            "model_name_or_path": "Qwen3.5-9B",
        }
        records, trajectory_id = common.make_trajectory(
            model_key="qwen35_9b",
            model_path=str(MODEL.resolve()),
            task=tasks[task_id],
            row=row,
            prediction=prediction,
            official_status={"status": state},
            source_path=source_status.parent,
            source_row_path=row_path,
        )
        destination = "resolved_trajectories" if state == "resolved" else "failed_trajectories"
        trajectory = work / destination / f"{task_id}_{trajectory_id[:8]}.jsonl"
        common.stable_write(trajectory, common.trajectory_bytes(records))
        if state == "resolved":
            resolved.append(task_id)
            common.stable_json(
                ARTIFACT / "memory" / f"{trajectory_id}.json",
                common.memory_payload(records, trajectory, task_id),
            )
        else:
            unresolved.append(task_id)
        evidence.append({
            "task_id": task_id,
            "split_role": "train",
            "official_status": state,
            "official_status_path": str(status_path),
            "official_status_sha256": common.sha256_file(status_path),
            "source_row": str(row_path),
            "source_row_sha256": common.sha256_file(row_path),
            "trajectory": str(trajectory),
            "trajectory_sha256": common.sha256_file(trajectory),
        })
    common.stable_json(work / "resolved_tasks.json", resolved)
    common.stable_json(work / "unresolved_tasks.json", unresolved)
    common.stable_write(work / "train_ids.txt", train_file.read_bytes())
    common.stable_write(work / "test_ids.txt", test_file.read_bytes())
    common.stable_json(work / "source_evidence.json", evidence)
    manifest = {
        "schema_version": 1,
        "protocol_id": common.PROTOCOL_ID,
        "dataset": "swe_lite",
        "model_key": "qwen35_9b",
        "model_path": str(MODEL.resolve()),
        "official_model": "qwen35-9b-act-baseline-final",
        "official_summary_sha256": common.sha256_file(CANONICAL / "summary.json"),
        "official_all_binary": True,
        "train_count": 150,
        "test_count": 150,
        "train_sha256": common.TRAIN_SHA256,
        "test_sha256": common.TEST_SHA256,
        "train_test_overlap": 0,
        "resolved": len(resolved),
        "unresolved": len(unresolved),
        "source_evidence_sha256": common.sha256_file(work / "source_evidence.json"),
        "ground_truth_policy": "train-only reference patch is exposed only to guarded locator retry",
        "test_trajectory_count": 0,
    }
    common.stable_json(ARTIFACT / "preparation_manifest.json", manifest)
    common.atomic_json(ARTIFACT / "frozen_manifest.json", {
        "schema_version": 2,
        "protocol_id": common.PROTOCOL_ID,
        "dataset": "swe_lite",
        "model_key": "qwen35_9b",
        "model_path": str(MODEL.resolve()),
        "status": "training",
        "train_split_sha256": common.TRAIN_SHA256,
        "test_split_sha256": common.TEST_SHA256,
        "train_test_overlap": 0,
        "train_count": 150,
        "processed_train_cases": 150,
        "resolved_memory_cases": len(resolved),
        "eligible_failed_trajectories": len(unresolved),
        "ground_truth_locator_retry_only": True,
        "test_trajectory_count": 0,
    })
    common.atomic_json(work / "training_state.json", common.training_state(ARTIFACT))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
