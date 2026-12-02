#!/usr/bin/env python3
"""Strictly audit and optionally repair one frozen MICA skills package.

The legacy freeze gate proved CA result coverage but only counted memory files.
That allowed stale failed/rejected trajectories and duplicate task IDs to remain
retrievable.  This tool makes the artifact contract exact:

    memory task IDs == resolved train IDs UNION formal CA recovery successes

Repair mode is recoverable: non-canonical files are moved to a quarantine tree,
never deleted.  Surviving memory and skills receive source evidence and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FEEDBACK_SKILL_ID = "skill_feedback_summary"
RECONSTRUCTION_MAX_DELTA_S = 15 * 60
SCHEMA_VERSION = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(value, list) or not all(isinstance(row, str) for row in value):
        raise ValueError(f"expected a list of IDs in {path}")
    return value


def read_latest_results(path: Path, requested: set[str]) -> tuple[dict[str, dict], list[dict]]:
    latest: dict[str, dict] = {}
    outside: list[dict] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            outside.append({"line": line_number, "reason": "invalid_json"})
            continue
        task_id = row.get("task_id")
        if task_id in requested:
            latest[str(task_id)] = row
        else:
            outside.append(
                {"line": line_number, "task_id": task_id, "reason": "not_requested"}
            )
    return latest, outside


def parse_timestamp(raw: str) -> datetime:
    value = raw.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def relative_evidence_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def load_trajectory_identity(path: Path) -> tuple[str | None, str | None]:
    """Read a trajectory ID/task ID without loading a potentially huge JSONL."""
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for _, line in zip(range(20), stream):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("record_type") in {"meta", "metadata"}:
                    return row.get("trajectory_id"), row.get("task_id")
                if "trajectory_id" in row and "task_id" in row:
                    return row.get("trajectory_id"), row.get("task_id")
    except OSError:
        pass
    return None, None


def recovery_evidence(
    root: Path, latest: dict[str, dict]
) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for task_id, row in latest.items():
        if row.get("final_success") is not True:
            continue
        successful_rounds = [
            round_row
            for round_row in row.get("rounds", [])
            if round_row.get("rewind_success") is True
        ]
        if not successful_rounds:
            continue
        round_row = successful_rounds[-1]
        trajectory = Path(str(round_row.get("new_trajectory_path", "")))
        trajectory_id, trajectory_task_id = load_trajectory_identity(trajectory)
        evidence[task_id] = {
            "task_id": task_id,
            "trajectory_id": trajectory_id,
            "trajectory_task_id": trajectory_task_id,
            "trajectory_path": trajectory,
            "trajectory_sha256": sha256_file(trajectory) if trajectory.is_file() else None,
            "trajectory_mtime": trajectory.stat().st_mtime if trajectory.is_file() else None,
            "recovery_round": round_row.get("round_num"),
            "validation_protocol": row.get("validation_protocol"),
            "result_row_sha256": sha256_json(row),
        }
    return evidence


def resolved_evidence(root: Path, task_id: str) -> dict[str, Any]:
    candidates = sorted((root / "work/resolved_trajectories").glob(f"{task_id}_*.jsonl"))
    trajectory = candidates[-1] if candidates else None
    trajectory_id = None
    if trajectory is not None:
        trajectory_id, _ = load_trajectory_identity(trajectory)
    return {
        "task_id": task_id,
        "trajectory_id": trajectory_id,
        "trajectory_path": trajectory,
        "trajectory_sha256": sha256_file(trajectory) if trajectory and trajectory.is_file() else None,
    }


def load_memory(memory_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    rows: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(memory_dir.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            value = {"_invalid_json": True}
        rows.append((path, value))
    return rows


def choose_canonical_memory(
    candidates: list[tuple[Path, dict[str, Any]]],
    expected_trajectory_id: str | None,
) -> tuple[Path, dict[str, Any]]:
    def score(item: tuple[Path, dict[str, Any]]) -> tuple[int, int, int, int, str]:
        path, row = item
        return (
            int(bool(expected_trajectory_id) and row.get("trajectory_id") == expected_trajectory_id),
            int(bool(row.get("internal_states"))),
            int(row.get("success") is True),
            len(row.get("key_steps") or []),
            path.name,
        )

    return max(candidates, key=score)


def quarantine_file(
    source: Path,
    quarantine_memory: Path,
    reason: str,
    records: list[dict[str, Any]],
) -> None:
    quarantine_memory.mkdir(parents=True, exist_ok=True)
    destination = quarantine_memory / source.name
    if destination.exists():
        destination = destination.with_name(
            f"{destination.stem}.{sha256_file(source)[:12]}{destination.suffix}"
        )
    source_sha = sha256_file(source)
    shutil.move(str(source), str(destination))
    records.append(
        {
            "source": str(source),
            "destination": str(destination),
            "sha256": source_sha,
            "reason": reason,
        }
    )


def normalize_memory(
    *,
    root: Path,
    dataset: str,
    resolved: set[str],
    recovered: dict[str, dict[str, Any]],
    repair: bool,
    quarantine_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected = resolved | set(recovered)
    loaded = load_memory(root / "memory")
    grouped: dict[str | None, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path, row in loaded:
        grouped[row.get("task_id")].append((path, row))

    issues: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    canonical: dict[str, tuple[Path, dict[str, Any]]] = {}

    for task_id, candidates in grouped.items():
        if task_id not in expected:
            for path, _ in candidates:
                issues.append({"kind": "memory_outside_whitelist", "task_id": task_id, "path": str(path)})
                if repair:
                    quarantine_file(
                        path,
                        quarantine_root / dataset / "memory",
                        "outside_exact_memory_whitelist",
                        quarantine_records,
                    )
            continue

        expected_trajectory_id = (
            recovered[task_id].get("trajectory_id")
            if task_id in recovered
            else resolved_evidence(root, str(task_id)).get("trajectory_id")
        )
        selected = choose_canonical_memory(candidates, expected_trajectory_id)
        canonical[str(task_id)] = selected
        for candidate in candidates:
            if candidate[0] == selected[0]:
                continue
            issues.append({"kind": "duplicate_memory_task", "task_id": task_id, "path": str(candidate[0])})
            if repair:
                quarantine_file(
                    candidate[0],
                    quarantine_root / dataset / "memory",
                    "duplicate_task_id_noncanonical",
                    quarantine_records,
                )

    missing = sorted(expected - set(canonical))
    issues.extend({"kind": "missing_expected_memory", "task_id": task_id} for task_id in missing)

    if repair:
        for task_id, (path, row) in canonical.items():
            if task_id in recovered:
                source = recovered[task_id]
                branch = "ca_recovered"
                provenance = {
                    "schema_version": 1,
                    "dataset": dataset,
                    "split_role": "train",
                    "branch": branch,
                    "task_id": task_id,
                    "source_trajectory_path": relative_evidence_path(source["trajectory_path"], root),
                    "source_trajectory_sha256": source.get("trajectory_sha256"),
                    "result_row_sha256": source.get("result_row_sha256"),
                    "recovery_round": source.get("recovery_round"),
                    "validation_protocol": source.get("validation_protocol"),
                    "audit_status": "verified_from_formal_result",
                }
            else:
                source = resolved_evidence(root, task_id)
                branch = "resolved_baseline"
                source_path = source.get("trajectory_path")
                provenance = {
                    "schema_version": 1,
                    "dataset": dataset,
                    "split_role": "train",
                    "branch": branch,
                    "task_id": task_id,
                    "source_trajectory_path": (
                        relative_evidence_path(source_path, root) if source_path else None
                    ),
                    "source_trajectory_sha256": source.get("trajectory_sha256"),
                    "validation_protocol": "official_instance_image_v1",
                    "audit_status": "verified_from_resolved_branch",
                }
            row["artifact_schema_version"] = SCHEMA_VERSION
            row["success"] = True
            row["provenance"] = provenance
            atomic_write_json(path, row)

    return issues, quarantine_records


def build_skill_source_case(
    root: Path,
    event_type: str,
    event_date: str,
    source: dict[str, Any],
    delta_s: float,
) -> dict[str, Any]:
    trajectory = source["trajectory_path"]
    return {
        "schema_version": 1,
        "task_id": source["task_id"],
        "trajectory_id": source.get("trajectory_id"),
        "source_trajectory_path": relative_evidence_path(trajectory, root),
        "source_trajectory_sha256": source.get("trajectory_sha256"),
        "result_row_sha256": source.get("result_row_sha256"),
        "training_event": event_type,
        "history_date": event_date,
        "recovery_round": source.get("recovery_round"),
        "validation_protocol": source.get("validation_protocol"),
        "provenance_method": "reconstructed_from_history_timestamp_and_replay_mtime",
        "time_delta_seconds": round(delta_s, 3),
    }


def default_trigger_keywords(skill: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for value in skill.get("applicable_error_types") or []:
        if value and value not in values:
            values.append(str(value))
    name = str(skill.get("name") or "")
    if name and name not in values:
        values.append(name)
    return values


def write_skills_index(skills_dir: Path, skills: list[dict[str, Any]]) -> None:
    lines = [
        "# Skills Index",
        "",
        "*Progressive disclosure: this file shows applicability, triggers, provenance, usage, and hook-script availability.*",
        "",
    ]
    for skill in skills:
        skill_id = str(skill.get("skill_id"))
        script_path = skills_dir / skill_id / "script.py"
        gotchas = skill.get("gotchas") or []
        lines.extend(
            [
                f"## {skill_id}: {skill.get('name')} (v{skill.get('version')})",
                f"- **Applies to**: {', '.join(skill.get('applicable_error_types') or [])}",
                f"- **Trigger keywords**: {', '.join(skill.get('trigger_keywords') or [])}",
                f"- **Gotchas**: {len(gotchas)} recorded | first: {(gotchas[0] if gotchas else '(none)')}",
                f"- **Usage**: {skill.get('usage_count', 0)} uses, {skill.get('success_count', 0)} successes",
                f"- **Provenance**: {skill.get('provenance_status')} | {len(skill.get('source_cases') or [])} source events",
                f"- **Has vLLM script**: {script_path.is_file()}",
                "",
            ]
        )
    (skills_dir / "skills_index.md").write_text("\n".join(lines), encoding="utf-8")


def normalize_skills(
    *,
    root: Path,
    recovered: dict[str, dict[str, Any]],
    repair: bool,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    skill_files = sorted((root / "skills").glob("*/skill.json"))
    recovered_with_time = [
        source for source in recovered.values() if source.get("trajectory_mtime") is not None
    ]
    normalized: list[dict[str, Any]] = []

    for path in skill_files:
        skill = json.loads(path.read_text(encoding="utf-8"))
        skill_id = str(skill.get("skill_id") or path.parent.name)
        if skill_id == "skill_007_verify_exploratory_stability" and skill.get("name") == "verify_exploratory_stability":
            issues.append({"kind": "duplicate_semantic_skill_name", "skill_id": skill_id})
            if repair:
                skill["name"] = "require_probe_evidence_for_context_ignorance"

        if not skill.get("trigger_keywords"):
            issues.append({"kind": "empty_trigger_keywords", "skill_id": skill_id})
            if repair:
                skill["trigger_keywords"] = default_trigger_keywords(skill)
        if not skill.get("gotchas") and skill_id != FEEDBACK_SKILL_ID:
            issues.append({"kind": "empty_gotchas", "skill_id": skill_id})
            if repair:
                skill["gotchas"] = [
                    "Apply only when the recorded trajectory evidence and applicable error type match; do not infer missing probe signals."
                ]

        if skill_id == FEEDBACK_SKILL_ID:
            skill.setdefault("source_cases", [])
            skill["provenance_status"] = "system_fixed_id"
        elif not skill.get("source_cases"):
            reconstructed: list[dict[str, Any]] = []
            for history in skill.get("history") or []:
                event_date = history.get("date")
                event_type = str(history.get("type") or "UNKNOWN")
                if not event_date or not recovered_with_time:
                    continue
                timestamp = parse_timestamp(str(event_date)).timestamp()
                source = min(
                    recovered_with_time,
                    key=lambda row: abs(float(row["trajectory_mtime"]) - timestamp),
                )
                delta_s = abs(float(source["trajectory_mtime"]) - timestamp)
                if delta_s <= RECONSTRUCTION_MAX_DELTA_S:
                    reconstructed.append(
                        build_skill_source_case(root, event_type, str(event_date), source, delta_s)
                    )
                    history["source_case"] = reconstructed[-1]
            if reconstructed:
                if repair:
                    skill["source_cases"] = reconstructed
                    skill["provenance_status"] = "reconstructed_from_persisted_evidence"
            else:
                issues.append({"kind": "missing_skill_provenance", "skill_id": skill_id})
                if repair:
                    skill["source_cases"] = []
                    skill["provenance_status"] = "missing"

        if repair:
            atomic_write_json(path, skill)
        normalized.append(skill)

    if repair:
        write_skills_index(root / "skills", normalized)
    return issues


def strict_audit(
    *,
    root: Path,
    dataset: str,
    train: set[str],
    test: set[str],
    resolved: set[str],
    requested: set[str],
    latest: dict[str, dict],
    outside_results: list[dict],
) -> dict[str, Any]:
    recovered = {task_id for task_id, row in latest.items() if row.get("final_success") is True}
    expected_memory = resolved | recovered
    memory_rows = load_memory(root / "memory")
    memory_ids = [row.get("task_id") for _, row in memory_rows]
    duplicate_memory_ids = sorted(
        str(task_id) for task_id, count in Counter(memory_ids).items() if count > 1
    )
    memory_outside = sorted(str(task_id) for task_id in set(memory_ids) - expected_memory)
    memory_missing = sorted(expected_memory - set(memory_ids))
    memory_false = sorted(
        str(row.get("task_id")) for _, row in memory_rows if row.get("success") is not True
    )
    memory_without_provenance = sorted(
        str(row.get("task_id"))
        for _, row in memory_rows
        if not isinstance(row.get("provenance"), dict) or not row.get("provenance")
    )
    memory_test_overlap = sorted(set(memory_ids) & test)

    skill_rows: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted((root / "skills").glob("*/skill.json")):
        skill_rows.append((path, json.loads(path.read_text(encoding="utf-8"))))
    skill_ids = [row.get("skill_id") for _, row in skill_rows]
    analysis_names = [
        row.get("name") for _, row in skill_rows if row.get("skill_id") != FEEDBACK_SKILL_ID
    ]
    duplicate_skill_ids = sorted(
        str(value) for value, count in Counter(skill_ids).items() if count > 1
    )
    duplicate_skill_names = sorted(
        str(value) for value, count in Counter(analysis_names).items() if count > 1
    )
    feedback_count = sum(row.get("skill_id") == FEEDBACK_SKILL_ID for _, row in skill_rows)
    skill_provenance_errors: list[dict[str, Any]] = []
    for path, row in skill_rows:
        if row.get("skill_id") == FEEDBACK_SKILL_ID:
            if row.get("provenance_status") != "system_fixed_id":
                skill_provenance_errors.append({"skill_id": row.get("skill_id"), "reason": "feedback_status"})
            continue
        source_cases = row.get("source_cases") or []
        if not source_cases:
            skill_provenance_errors.append({"skill_id": row.get("skill_id"), "reason": "missing_sources"})
            continue
        for source in source_cases:
            if source.get("task_id") not in recovered:
                skill_provenance_errors.append(
                    {"skill_id": row.get("skill_id"), "reason": "source_not_formal_recovery", "task_id": source.get("task_id")}
                )
            evidence_path = Path(str(source.get("source_trajectory_path") or ""))
            if not evidence_path.is_absolute():
                evidence_path = root / evidence_path
            if not evidence_path.is_file() or sha256_file(evidence_path) != source.get("source_trajectory_sha256"):
                skill_provenance_errors.append(
                    {"skill_id": row.get("skill_id"), "reason": "source_hash_mismatch", "task_id": source.get("task_id")}
                )

    missing_results = sorted(requested - set(latest))
    branch_overlap = sorted(resolved & requested)
    train_coverage = resolved | requested
    # Lite's corrected protocol requires every train ID to enter exactly one
    # resolved/unresolved branch.  Verified additionally preserves audited
    # generation/eval/empty-patch exclusions, so those train IDs are scanned
    # but intentionally absent from the two memory-producing branches.
    require_full_branch_coverage = dataset == "swe_lite"
    errors = {
        "train_missing_from_branches": (
            sorted(train - train_coverage) if require_full_branch_coverage else []
        ),
        "train_unexpected_in_branches": sorted(train_coverage - train),
        "branch_overlap": branch_overlap,
        "missing_requested_results": missing_results,
        "memory_missing": memory_missing,
        "memory_outside_whitelist": memory_outside,
        "duplicate_memory_task_ids": duplicate_memory_ids,
        "memory_success_false": memory_false,
        "memory_without_provenance": memory_without_provenance,
        "memory_test_overlap": memory_test_overlap,
        "duplicate_skill_ids": duplicate_skill_ids,
        "duplicate_analysis_skill_names": duplicate_skill_names,
        "skill_provenance_errors": skill_provenance_errors,
        "feedback_summary_count_error": [] if feedback_count == 1 else [feedback_count],
    }
    valid = not any(errors.values())
    memory_sha = hashlib.sha256(
        b"".join(
            path.read_bytes()
            for path, _ in sorted(memory_rows, key=lambda item: item[0].name)
        )
    ).hexdigest()
    skill_sha = hashlib.sha256(
        b"".join(path.read_bytes() for path, _ in skill_rows)
    ).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "valid": valid,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "contract": "memory == resolved_train UNION formal_requested_final_success",
        "counts": {
            "train": len(train),
            "test": len(test),
            "resolved": len(resolved),
            "requested_ca": len(requested),
            "recorded_ca": len(latest),
            "recovered_ca": len(recovered),
            "expected_memory": len(expected_memory),
            "actual_memory_files": len(memory_rows),
            "actual_memory_unique_tasks": len(set(memory_ids)),
            "analysis_skills": sum(row.get("skill_id") != FEEDBACK_SKILL_ID for _, row in skill_rows),
            "feedback_summary_skills": feedback_count,
            "outside_result_rows_ignored": len(outside_results),
        },
        "hashes": {
            "expected_memory_task_ids_sha256": hashlib.sha256(
                ("\n".join(sorted(expected_memory)) + "\n").encode()
            ).hexdigest(),
            "memory_files_sha256": memory_sha,
            "skill_files_sha256": skill_sha,
        },
        "errors": errors,
        "outside_result_rows": outside_results,
        "notes": {
            "train_ids_not_in_memory_branches": sorted(train - train_coverage),
            "full_branch_coverage_required": require_full_branch_coverage,
        },
    }


def update_manifests(root: Path, audit: dict[str, Any]) -> None:
    if not audit.get("valid"):
        raise RuntimeError("refusing to update frozen manifest from invalid strict audit")
    audit_path = root / "ARTIFACT_AUDIT.json"
    audit_sha = sha256_file(audit_path)
    manifest_path = root / "frozen_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "schema_version": SCHEMA_VERSION,
            "strict_artifact_validation": True,
            "artifact_audit_sha256": audit_sha,
            "memory_expected_count": audit["counts"]["expected_memory"],
            "memory_file_count": audit["counts"]["actual_memory_files"],
            "memory_unique_task_count": audit["counts"]["actual_memory_unique_tasks"],
            "memory_task_id_sha256": audit["hashes"]["expected_memory_task_ids_sha256"],
            "memory_files_sha256": audit["hashes"]["memory_files_sha256"],
            "skill_sha256": audit["hashes"]["skill_files_sha256"],
            "skill_provenance_required": True,
            "strict_revalidated_at": audit["audited_at"],
        }
    )
    atomic_write_json(manifest_path, manifest)
    validation_path = root / "manifest_validation.json"
    validation = {
        "valid": True,
        "strict_artifact_validation": True,
        "artifact_audit_sha256": audit_sha,
        "manifest": manifest,
    }
    atomic_write_json(validation_path, validation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--test-ids", type=Path, required=True)
    parser.add_argument("--resolved-tasks", type=Path, required=True)
    parser.add_argument("--unresolved-tasks", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--quarantine-root", type=Path, required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--update-manifest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    train = set(read_ids(args.train_ids))
    test = set(read_ids(args.test_ids))
    resolved = set(read_ids(args.resolved_tasks))
    requested = set(read_ids(args.unresolved_tasks))
    latest, outside_results = read_latest_results(args.results, requested)
    recovered = recovery_evidence(root, latest)

    quarantine_records: list[dict[str, Any]] = []
    if args.repair:
        _, quarantine_records = normalize_memory(
            root=root,
            dataset=args.dataset,
            resolved=resolved,
            recovered=recovered,
            repair=True,
            quarantine_root=args.quarantine_root.resolve(),
        )
        normalize_skills(root=root, recovered=recovered, repair=True)
        if quarantine_records:
            quarantine_manifest = args.quarantine_root / args.dataset / "QUARANTINE_MANIFEST.json"
            existing: list[dict[str, Any]] = []
            if quarantine_manifest.is_file():
                existing_value = json.loads(quarantine_manifest.read_text(encoding="utf-8"))
                existing = existing_value.get("records", [])
            atomic_write_json(
                quarantine_manifest,
                {
                    "schema_version": 1,
                    "dataset": args.dataset,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "records": existing + quarantine_records,
                },
            )

    audit = strict_audit(
        root=root,
        dataset=args.dataset,
        train=train,
        test=test,
        resolved=resolved,
        requested=requested,
        latest=latest,
        outside_results=outside_results,
    )
    atomic_write_json(root / "ARTIFACT_AUDIT.json", audit)
    if args.update_manifest:
        update_manifests(root, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
