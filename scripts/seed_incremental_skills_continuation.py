#!/usr/bin/env python3
"""Seed a corrected train split from an existing frozen skills artifact.

This is deliberately an incremental migration, not a new training run.  It
keeps compatible skills, memories, result rows, and source trajectories; drops
anything outside the corrected train split; and leaves only never-trained
cases plus prior semantic recovery failures for the continuation pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


def read_ids(path: Path) -> set[str]:
    return {value.strip() for value in path.read_text().splitlines() if value.strip()}


def read_json_ids(path: Path) -> set[str]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"expected a JSON string list: {path}")
    return set(value)


def read_latest_results(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        task_id = str(row.get("task_id") or "")
        if task_id:
            rows[task_id] = row
    return rows


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content)
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_exact(source: Path, destination: Path) -> None:
    """Copy once, refusing to silently replace a different continuation file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_file() and sha256(source) == sha256(destination):
            return
        raise ValueError(f"destination collision: {destination}")
    shutil.copy2(source, destination)


def copy_memory_compatible(
    source: Path,
    destination: Path,
    *,
    destination_root: Path,
) -> None:
    """Seed memory idempotently while preserving a later provenance repair.

    The frozen-artifact validator is allowed to replace only ``provenance``
    after it resolves a replay trajectory to the destination artifact.  A
    later continuation pass must keep that repair instead of treating the
    resulting byte difference as a collision.  Every learned/core field must
    still match exactly, and the retained provenance must resolve to evidence
    with the declared hash.
    """
    if not destination.exists():
        copy_exact(source, destination)
        return
    if destination.is_file() and sha256(source) == sha256(destination):
        return
    if not destination.is_file():
        raise ValueError(f"destination collision: {destination}")

    source_row = json.loads(source.read_text())
    destination_row = json.loads(destination.read_text())
    source_core = {key: value for key, value in source_row.items() if key != "provenance"}
    destination_core = {
        key: value for key, value in destination_row.items() if key != "provenance"
    }
    if source_core != destination_core:
        raise ValueError(f"destination memory core collision: {destination}")

    def provenance_is_valid(row: dict[str, Any]) -> bool:
        provenance = row.get("provenance")
        task_id = str(row.get("task_id") or "")
        if not isinstance(provenance, dict) or provenance.get("task_id") != task_id:
            return False
        evidence = Path(str(provenance.get("source_trajectory_path") or ""))
        if not evidence.is_absolute():
            evidence = destination_root / evidence
        return bool(
            evidence.is_file()
            and sha256(evidence) == provenance.get("source_trajectory_sha256")
        )

    if provenance_is_valid(destination_row):
        return
    # A prior buggy repair could leave a provenance path that no longer
    # exists.  The source trajectory has already been seeded above, so restore
    # the exact legacy row only when its own evidence validates in the new
    # root.  Core-field equality above prevents learned data from being lost.
    if provenance_is_valid(source_row):
        atomic_write(destination, source.read_text())
        return
    raise ValueError(f"destination memory evidence collision: {destination}")


def task_trajectory_files(root: Path, branch: str, task_id: str) -> list[Path]:
    return sorted((root / "work" / branch).glob(f"{task_id}_*.jsonl"))


def is_infrastructure_row(row: dict[str, Any]) -> bool:
    return bool(
        row.get("ca_analysis_failed")
        or row.get("final_failure_reason") == "infrastructure"
        or any(
            round_row.get("reflection_reason") == "infrastructure"
            for round_row in row.get("rounds") or []
        )
    )


def seed(args: argparse.Namespace) -> dict[str, Any]:
    legacy = args.legacy_root.resolve()
    destination = args.destination_root.resolve()
    train = read_ids(args.train_ids)
    test = read_ids(args.test_ids)
    if train & test:
        raise ValueError(f"train/test overlap: {sorted(train & test)}")

    legacy_resolved = read_json_ids(legacy / "work/resolved_tasks.json")
    legacy_unresolved = read_json_ids(legacy / "work/unresolved_tasks.json")
    if legacy_resolved & legacy_unresolved:
        raise ValueError("legacy resolved/unresolved branches overlap")

    current_resolved = read_json_ids(destination / "work/resolved_tasks.json")
    current_unresolved = read_json_ids(destination / "work/unresolved_tasks.json")
    if current_resolved & current_unresolved:
        raise ValueError("current resolved/unresolved branches overlap")
    if (current_resolved | current_unresolved) - train:
        raise ValueError(
            "current supervision contains IDs outside the corrected training split: "
            f"{sorted((current_resolved | current_unresolved) - train)}"
        )

    # Preserve old branch decisions for compatible cases.  Only cases absent
    # from the old frozen branches use the newly completed supervision ledger.
    preserved_resolved = legacy_resolved & train
    preserved_unresolved = legacy_unresolved & train
    previously_covered = preserved_resolved | preserved_unresolved
    never_trained = train - previously_covered
    missing_new_supervision = never_trained - (current_resolved | current_unresolved)
    if missing_new_supervision:
        raise ValueError(
            "current supervision is required only for never-trained corrected-split "
            f"cases, but these IDs are missing: {sorted(missing_new_supervision)}"
        )
    final_resolved = preserved_resolved | (never_trained & current_resolved)
    final_unresolved = preserved_unresolved | (never_trained & current_unresolved)
    if final_resolved & final_unresolved or final_resolved | final_unresolved != train:
        raise ValueError("incremental branch construction failed exact train coverage")

    # Preserve the exact original trajectories used by the old training run.
    for branch, task_ids in (
        ("resolved_trajectories", preserved_resolved),
        ("trajectories", preserved_unresolved),
    ):
        for task_id in sorted(task_ids):
            sources = task_trajectory_files(legacy, branch, task_id)
            if not sources:
                raise ValueError(f"missing legacy {branch} trajectory for {task_id}")
            for source in sources:
                copy_exact(source, destination / "work" / branch / source.name)

    atomic_write_json(destination / "work/resolved_tasks.json", sorted(final_resolved))
    atomic_write_json(destination / "work/unresolved_tasks.json", sorted(final_unresolved))

    legacy_results = read_latest_results(legacy / "work/training_results/results.jsonl")
    destination_results_path = destination / "work/training_results/results.jsonl"
    destination_results = read_latest_results(destination_results_path)
    # A legacy result is valid only for the legacy unresolved branch.  This
    # intentionally excludes stale rows for cases later promoted to resolved.
    migrated_results = {
        task_id: row
        for task_id, row in legacy_results.items()
        if task_id in preserved_unresolved
    }
    # New continuation rows always win on rerun; both sides are train-filtered.
    merged_results = dict(migrated_results)
    merged_results.update(
        {
            task_id: row
            for task_id, row in destination_results.items()
            if task_id in final_unresolved
        }
    )
    result_text = "".join(
        json.dumps(merged_results[task_id], sort_keys=True, ensure_ascii=False) + "\n"
        for task_id in sorted(merged_results)
    )
    atomic_write(destination_results_path, result_text)

    recovered_legacy = {
        task_id
        for task_id, row in migrated_results.items()
        if row.get("final_success") is True and not is_infrastructure_row(row)
    }
    allowed_memory = preserved_resolved | recovered_legacy
    migrated_memory = 0
    for source in sorted((legacy / "memory").glob("*.json")):
        row = json.loads(source.read_text())
        task_id = str(row.get("task_id") or row.get("provenance", {}).get("task_id") or "")
        if task_id not in allowed_memory:
            continue
        copy_memory_compatible(
            source,
            destination / "memory" / source.name,
            destination_root=destination,
        )
        migrated_memory += 1

    # Skills may be retained only when every recorded source case is a valid
    # recovered case in the corrected training split.  Copy their replay
    # evidence too so the new frozen artifact remains self-contained.
    migrated_skills: list[str] = []
    for skill_file in sorted((legacy / "skills").glob("*/skill.json")):
        skill = json.loads(skill_file.read_text())
        skill_id = str(skill.get("skill_id") or skill_file.parent.name)
        source_cases = skill.get("source_cases") or []
        if skill_id != "skill_feedback_summary":
            source_ids = {str(row.get("task_id") or "") for row in source_cases}
            if not source_ids or not source_ids <= recovered_legacy:
                raise ValueError(
                    f"skill {skill_id} has sources outside compatible recovered train cases: "
                    f"{sorted(source_ids - recovered_legacy)}"
                )
            if source_ids & test:
                raise ValueError(f"skill {skill_id} contains held-out source cases")
            for source_case in source_cases:
                evidence = Path(str(source_case.get("source_trajectory_path") or ""))
                if not evidence.is_absolute():
                    evidence = legacy / evidence
                if not evidence.is_file() or sha256(evidence) != source_case.get(
                    "source_trajectory_sha256"
                ):
                    raise ValueError(f"skill evidence mismatch: {skill_id}: {evidence}")
                relative = evidence.relative_to(legacy)
                copy_exact(evidence, destination / relative)
        target_dir = destination / "skills" / skill_file.parent.name
        if target_dir.exists():
            existing = target_dir / "skill.json"
            if not existing.is_file() or json.loads(existing.read_text()) != skill:
                # A continuation may have legitimately evolved this skill.
                # Never overwrite it on a later seeding pass.
                continue
        else:
            shutil.copytree(skill_file.parent, target_dir)
        migrated_skills.append(skill_id)

    # The index is descriptive and can be regenerated by SkillManager.  Seed it
    # only on the first migration, without copying historical usage rows that
    # may mention cases excluded by the corrected split.
    legacy_index = legacy / "skills/skills_index.md"
    destination_index = destination / "skills/skills_index.md"
    if legacy_index.is_file() and not destination_index.exists():
        copy_exact(legacy_index, destination_index)

    prior_semantic_failures = sorted(
        task_id
        for task_id, row in migrated_results.items()
        if row.get("final_success") is not True
        and not row.get("ground_truth_assisted")
        and not is_infrastructure_row(row)
        and row.get("validation_protocol") == "official_instance_image_v1"
    )
    first_attempt_ids = sorted(never_trained & final_unresolved)
    report = {
        "schema_version": 1,
        "mode": "incremental_from_existing_frozen_skills",
        "dataset": args.dataset,
        "legacy_root": str(legacy),
        "destination_root": str(destination),
        "train_count": len(train),
        "test_count": len(test),
        "train_test_overlap": 0,
        "preserved_resolved_cases": len(preserved_resolved),
        "preserved_unresolved_cases": len(preserved_unresolved),
        "never_trained_cases": len(never_trained),
        "current_supervision_covered_cases": len(
            train & (current_resolved | current_unresolved)
        ),
        "never_trained_unresolved_first_attempt_cases": len(first_attempt_ids),
        "never_trained_unresolved_first_attempt_ids": first_attempt_ids,
        "migrated_result_rows": len(migrated_results),
        "prior_semantic_failures_for_gt_locator": len(prior_semantic_failures),
        "prior_semantic_failure_ids": prior_semantic_failures,
        "migrated_memory_files": migrated_memory,
        "migrated_skill_ids": sorted(migrated_skills),
        "excluded_legacy_train_or_test_ids": sorted(
            (legacy_resolved | legacy_unresolved) - train
        ),
        "result_test_overlap": len(set(merged_results) & test),
        "memory_test_overlap": 0,
    }
    if report["result_test_overlap"]:
        raise ValueError("held-out result rows survived incremental migration")
    atomic_write_json(destination / "incremental_seed_manifest.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--test-ids", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    report = seed(parse_args())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
