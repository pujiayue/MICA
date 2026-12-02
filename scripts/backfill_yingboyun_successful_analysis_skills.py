#!/usr/bin/env python3
"""Replay missing train-only analysis-skill transactions from verified recoveries.

The multi-candidate selector is a read-only diagnostic pass.  Older runs fed
its ``MULTI_CANDIDATE`` transport marker to ``commit_training_outcome``, which
correctly refused to mutate the skill library.  This repair replays only the
missing supervised CA proposal/judge transaction for already validated train
recoveries.  It never reads a reference patch and never re-executes a case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from mica.act_agent.trajectory_recorder import TrajectoryRecorder  # noqa: E402
from run_ca_rewind_loop import build_critical_agent, load_config  # noqa: E402


VALIDATION_PROTOCOL = "official_instance_image_v1"
FEEDBACK_SKILL_ID = "skill_feedback_summary"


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


def append_audit(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def latest_results(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = str(row.get("task_id") or "")
        if task_id:
            latest[task_id] = row
    return latest


def read_ids(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(value, list) or not all(isinstance(row, str) for row in value):
        raise ValueError(f"invalid ID list: {path}")
    return set(value)


def analysis_skill_files(skills_dir: Path) -> list[Path]:
    result: list[Path] = []
    for path in sorted(skills_dir.glob("*/skill.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("skill_id") != FEEDBACK_SKILL_ID:
            result.append(path)
    return result


def committed_source_tasks(skills_dir: Path) -> set[str]:
    tasks: set[str] = set()
    for path in analysis_skill_files(skills_dir):
        row = json.loads(path.read_text(encoding="utf-8"))
        tasks.update(
            str(source.get("task_id"))
            for source in row.get("source_cases") or []
            if source.get("task_id")
        )
    return tasks


def recovery_round(row: dict[str, Any]) -> dict[str, Any]:
    rounds = [
        item
        for item in row.get("rounds") or []
        if isinstance(item, dict) and item.get("rewind_success") is True
    ]
    if not rounds:
        raise ValueError(f"successful row has no successful rewind round: {row.get('task_id')}")
    return rounds[-1]


def original_trajectory(root: Path, row: dict[str, Any]) -> Path:
    task_id = str(row["task_id"])
    trajectory_id = str(row.get("trajectory_id") or "")
    candidates = sorted((root / "work" / "failed_trajectories").glob(f"{task_id}_*.jsonl"))
    for path in candidates:
        meta, _ = TrajectoryRecorder.load(str(path))
        if meta.task_id == task_id and meta.trajectory_id == trajectory_id:
            return path.resolve()
    raise ValueError(f"original trajectory not found for {task_id}/{trajectory_id}")


def selected_error_type(row: dict[str, Any]) -> tuple[str, str]:
    proposal = row.get("analysis_proposal") or {}
    # The top-level fields are the accepted locator/recovery result.  The
    # nested proposal is an older read-only multi-candidate diagnostic and can
    # carry the same fallback category (notably ``early_commitment``) for every
    # candidate.  Prefer the durable accepted label and use the proposal only
    # for legacy rows that did not persist one.
    step_id = str(row.get("error_step_id") or proposal.get("error_step_id") or "")
    row_error_type = row.get("error_type")
    if row_error_type is not None and str(row_error_type).strip():
        return step_id, str(row_error_type).strip()
    for candidate in proposal.get("candidate_analyses") or []:
        if str(candidate.get("step_id") or "") == step_id:
            error_type = str(candidate.get("error_type") or "other")
            return step_id, error_type
    return step_id, "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--minimum-analysis-skills", type=int, default=3)
    args = parser.parse_args()

    root = args.artifact_root.resolve()
    skills_dir = root / "skills"
    results_path = root / "work" / "results" / "results.jsonl"
    audit_path = root / "work" / "skill_transaction_backfill.jsonl"
    train_ids = read_ids(root / "work" / "train_ids.txt")
    test_ids = read_ids(root / "work" / "test_ids.txt")
    if train_ids & test_ids:
        raise ValueError("train/test overlap detected")

    latest = latest_results(results_path)
    work: list[tuple[float, dict[str, Any], Path]] = []
    for task_id, row in latest.items():
        if row.get("final_success") is not True:
            continue
        if task_id not in train_ids or task_id in test_ids:
            raise ValueError(f"successful skill source is not train-only: {task_id}")
        if row.get("validation_protocol") != VALIDATION_PROTOCOL:
            raise ValueError(f"non-official validation source: {task_id}")
        recovered = Path(str(recovery_round(row).get("new_trajectory_path") or "")).resolve()
        try:
            recovered.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"recovery trajectory is outside artifact: {recovered}") from exc
        if not recovered.is_file():
            raise ValueError(f"recovery trajectory is missing: {recovered}")
        work.append((recovered.stat().st_mtime, row, recovered))
    work.sort(key=lambda item: (item[0], str(item[1].get("task_id"))))

    current_count = len(analysis_skill_files(skills_dir))
    if current_count >= args.minimum_analysis_skills:
        print(json.dumps({"state": "already_satisfied", "analysis_skills": current_count}))
        return 0

    cfg = load_config(str(args.config))
    ca = build_critical_agent(
        cfg,
        skills_dir=str(skills_dir),
        library_path=None,
        enable_thinking=True,
        memory_dir=str(root / "memory"),
        use_contrastive_memory=True,
        require_real_mi_hooks=True,
    )

    already = committed_source_tasks(skills_dir)
    for _, row, recovered in work:
        task_id = str(row["task_id"])
        if task_id in already:
            continue
        step_id, error_type = selected_error_type(row)
        # ``other`` is a valid supervised legacy label.  CriticalAgent
        # deliberately infers a canonical behavioral type from the selected
        # step context for that label, and JudgeLLM's documented taxonomy
        # accepts any canonical CA type for it.  Skipping these rows discarded
        # most successful fallback-locator cases and collapsed skill diversity.
        if not step_id:
            append_audit(audit_path, {
                "schema_version": 1,
                "task_id": task_id,
                "state": "skipped_missing_selected_step",
                "selected_step_id": step_id,
                "selected_error_type": error_type,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            })
            continue

        source = original_trajectory(root, row)
        meta, steps = TrajectoryRecorder.load(str(source))
        if not any(str(step.step_id) == step_id for step in steps):
            raise ValueError(f"selected step is absent from source trajectory: {task_id}/{step_id}")

        # This is the exact supervised proposal/judge API used by the normal
        # training path.  Inputs are the persisted train trajectory plus the
        # previously selected locator step/type; no reference patch is loaded.
        proposal = ca.evolve(
            trajectory_path=str(source),
            error_step_id=step_id,
            ground_truth_error_type=error_type,
        )
        result_hash = sha256_json(row)
        recovered_hash = sha256_file(recovered)
        round_row = recovery_round(row)
        source_case = {
            "schema_version": 1,
            "task_id": task_id,
            "trajectory_id": str(row.get("trajectory_id") or meta.trajectory_id),
            "source_trajectory_path": str(recovered.relative_to(root)),
            "source_trajectory_sha256": recovered_hash,
            "result_row_sha256": result_hash,
            "training_event": "official_ca_recovery_transaction_backfill_v1",
            "recovery_round": int(round_row.get("round_num") or 0),
            "validation_protocol": VALIDATION_PROTOCOL,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "provenance_method": "replayed_missing_multi_candidate_skill_transaction",
        }
        action = ca.commit_training_outcome(
            proposal,
            recovered=True,
            observation=(
                "Persisted official instance-image recovery succeeded; "
                f"result_row_sha256={result_hash}"
            ),
            source_case=source_case,
        )
        append_audit(audit_path, {
            "schema_version": 1,
            "task_id": task_id,
            "state": "committed" if action != "SKIP" else "not_committed",
            "action": action,
            "selected_step_id": step_id,
            "selected_error_type": error_type,
            "judge_correct": proposal.judge_correct,
            "judge_score": proposal.judge_score,
            "skill_decision": proposal.skill_decision,
            "result_row_sha256": result_hash,
            "source_trajectory_sha256": sha256_file(source),
            "recovery_trajectory_sha256": recovered_hash,
            "reference_patch_read": False,
            "test_trajectory_read": False,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        })
        if action != "SKIP":
            already.add(task_id)

    final_count = len(analysis_skill_files(skills_dir))
    payload = {
        "state": "complete" if final_count >= args.minimum_analysis_skills else "insufficient",
        "analysis_skills": final_count,
        "minimum_analysis_skills": args.minimum_analysis_skills,
        "successful_sources": len(work),
        "committed_source_tasks": len(committed_source_tasks(skills_dir)),
        "audit": str(audit_path),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if final_count >= args.minimum_analysis_skills else 1


if __name__ == "__main__":
    raise SystemExit(main())
