#!/usr/bin/env python3
"""Validate a train-only frozen skills package before any test arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from paths import REPO_ROOT
from policy import dataset_config


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def concatenated_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_strict_package(manifest_path: Path, manifest: dict) -> list[str]:
    """Verify the schema-v2 exact-memory package and its source evidence."""
    root = manifest_path.parent
    errors: list[str] = []
    audit_path = root / "ARTIFACT_AUDIT.json"
    if not audit_path.is_file():
        return ["strict package is missing ARTIFACT_AUDIT.json"]
    try:
        audit = json.loads(audit_path.read_text())
    except json.JSONDecodeError:
        return ["ARTIFACT_AUDIT.json is invalid JSON"]
    if audit.get("valid") is not True:
        errors.append("ARTIFACT_AUDIT.valid must be true")
    if audit.get("dataset") != manifest.get("dataset"):
        errors.append("artifact audit dataset does not match manifest")
    if sha256(audit_path) != manifest.get("artifact_audit_sha256"):
        errors.append("artifact audit hash mismatch")

    memory_files = sorted((root / "memory").glob("*.json"), key=lambda path: path.name)
    skill_files = sorted((root / "skills").glob("*/skill.json"))
    counts = audit.get("counts", {})
    if len(memory_files) != int(manifest.get("memory_file_count", -1)):
        errors.append("memory file count does not match manifest")
    if len(memory_files) != int(counts.get("actual_memory_files", -1)):
        errors.append("memory file count does not match strict audit")
    if concatenated_sha256(memory_files) != manifest.get("memory_files_sha256"):
        errors.append("memory aggregate hash mismatch")
    if concatenated_sha256(skill_files) != manifest.get("skill_sha256"):
        errors.append("skill aggregate hash mismatch")

    seen_tasks: set[str] = set()
    for memory_path in memory_files:
        try:
            row = json.loads(memory_path.read_text())
        except json.JSONDecodeError:
            errors.append(f"invalid memory JSON: {memory_path.name}")
            continue
        task_id = str(row.get("task_id") or "")
        if not task_id or task_id in seen_tasks:
            errors.append(f"missing/duplicate memory task ID: {task_id!r}")
        seen_tasks.add(task_id)
        if row.get("success") is not True:
            errors.append(f"memory is not successful: {task_id}")
        provenance = row.get("provenance") or {}
        source = root / str(provenance.get("source_trajectory_path") or "")
        expected_hash = provenance.get("source_trajectory_sha256")
        if not source.is_file() or not expected_hash or sha256(source) != expected_hash:
            errors.append(f"memory source evidence missing/changed: {task_id}")

    for skill_path in skill_files:
        try:
            row = json.loads(skill_path.read_text())
        except json.JSONDecodeError:
            errors.append(f"invalid skill JSON: {skill_path}")
            continue
        if row.get("skill_id") == "skill_feedback_summary":
            if row.get("provenance_status") != "system_fixed_id":
                errors.append("feedback summary provenance status is invalid")
            continue
        for source_case in row.get("source_cases") or []:
            source = root / str(source_case.get("source_trajectory_path") or "")
            expected_hash = source_case.get("source_trajectory_sha256")
            if not source.is_file() or not expected_hash or sha256(source) != expected_hash:
                errors.append(
                    f"skill source evidence missing/changed: {row.get('skill_id')}"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("swe_lite", "swe_verified", "gaia"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    config = dataset_config(args.dataset)
    manifest = json.loads(args.manifest.read_text())
    train = REPO_ROOT / config["paper_train_ids"]
    test = REPO_ROOT / config["paper_test_ids"]
    errors = []
    frozen = manifest.get("status") == "frozen" or manifest.get("frozen") is True
    expected = {
        "dataset": args.dataset,
        "train_test_overlap": 0,
    }
    if not frozen:
        errors.append("artifact must declare status=frozen or frozen=true")
    for key, value in expected.items():
        if manifest.get(key) != value:
            errors.append(f"{key}: expected {value!r}, found {manifest.get(key)!r}")
    train_hash = manifest.get("train_split_sha256") or manifest.get("train_id_sha256")
    test_hash = manifest.get("test_split_sha256") or manifest.get("test_id_sha256")
    if train_hash != sha256(train):
        errors.append("train split hash does not match the current paper protocol")
    if test_hash != sha256(test):
        errors.append("test split hash does not match the current paper protocol")
    recovery_successes = manifest.get(
        "official_recovery_successes", manifest.get("recovered_cases", 0)
    )
    if int(recovery_successes or 0) < 1:
        errors.append("officially validated recovery successes must be >= 1")
    feedback_count = manifest.get(
        "feedback_summary_skills", manifest.get("feedback_summary_skill_count", 0)
    )
    if int(feedback_count or 0) != 1:
        errors.append("feedback summary skill count must equal 1")
    if manifest.get("strict_artifact_validation") is True:
        errors.extend(verify_strict_package(args.manifest, manifest))
    else:
        for item in manifest.get("artifacts", []):
            path = args.manifest.parent / item["path"]
            if not path.is_file() or sha256(path) != item["sha256"]:
                errors.append(f"artifact missing or changed: {item['path']}")
    print(json.dumps({"status": "fail" if errors else "ok", "errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
