#!/usr/bin/env python3
"""Write an auditable inventory for the formal train-only MICA skill package."""

from __future__ import annotations

import hashlib
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path("artifacts/training")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--expected-dataset",
        action="append",
        default=[],
        help="Dataset subdirectory required by an aggregate/root inventory.",
    )
    args = parser.parse_args()
    root = args.root
    output = root / "ARTIFACT_INVENTORY.json"
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "frozen_manifest.json"
    audit_path = root / "ARTIFACT_AUDIT.json"
    audit = {}
    if audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            audit = {"valid": False, "error": "invalid ARTIFACT_AUDIT.json"}
    strict_valid = bool(manifest.is_file() and audit.get("valid") is True)
    dataset_packages = []
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        child_manifest = child / "frozen_manifest.json"
        child_audit_path = child / "ARTIFACT_AUDIT.json"
        if not child_manifest.is_file() and not child_audit_path.is_file():
            continue
        child_audit = {}
        if child_audit_path.is_file():
            try:
                child_audit = json.loads(child_audit_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                child_audit = {"valid": False, "error": "invalid audit JSON"}
        dataset_packages.append({
            "dataset": child.name,
            "manifest_exists": child_manifest.is_file(),
            "strict_artifact_valid": bool(
                child_manifest.is_file() and child_audit.get("valid") is True
            ),
            "artifact_audit": str(child_audit_path),
            "counts": child_audit.get("counts", {}),
        })
    package_index = {row["dataset"]: row for row in dataset_packages}
    expected_datasets = list(dict.fromkeys(args.expected_dataset))
    aggregate_complete = bool(expected_datasets) and all(
        package_index.get(dataset, {}).get("strict_artifact_valid") is True
        for dataset in expected_datasets
    )
    if strict_valid:
        state = "frozen_ready"
    elif dataset_packages:
        state = "frozen_ready" if aggregate_complete else "partially_frozen"
    else:
        state = "not_trained"
    skill_files = sorted((root / "skills").glob("*/skill.json"))
    memory_files = sorted(p for p in (root / "memory").rglob("*") if p.is_file())
    payload = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_root": str(root),
        "state": state,
        "frozen_manifest": str(manifest),
        "manifest_exists": manifest.is_file(),
        "artifact_audit": str(audit_path),
        "artifact_audit_exists": audit_path.is_file(),
        "strict_artifact_valid": strict_valid,
        "aggregate_complete": aggregate_complete,
        "expected_datasets": expected_datasets,
        "dataset_packages": dataset_packages,
        "analysis_skill_count": sum(p.parent.name != "skill_feedback_summary" for p in skill_files),
        "feedback_summary_skill_count": sum(p.parent.name == "skill_feedback_summary" for p in skill_files),
        "memory_file_count": len(memory_files),
        "expected_memory_file_count": audit.get("counts", {}).get("expected_memory"),
        "memory_unique_task_count": audit.get("counts", {}).get("actual_memory_unique_tasks"),
        "skills": [
            {"skill_id": p.parent.name, "path": str(p), "sha256": sha256(p)}
            for p in skill_files
        ],
        "memory_files": [
            {"path": str(p), "sha256": sha256(p)} for p in memory_files
        ],
        "validity_rule": (
            "A frozen manifest and valid ARTIFACT_AUDIT.json are both required. "
            "Memory must exactly equal resolved-train union formal recovered-CA, "
            "with unique task IDs, success=true, provenance hashes, and no test IDs."
        ),
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
