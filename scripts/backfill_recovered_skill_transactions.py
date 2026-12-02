#!/usr/bin/env python3
"""Backfill missing skill transactions for retained successful recoveries.

The expensive Act replay and official validation are not repeated.  This tool
resumes from the persisted multi-candidate selection and real MI probe values,
reconstructs the selected mechanism report, and then runs the normal
NOPE/UPDATE/ADD transaction against the already-trained skills snapshot.

The original repair only selected GT-assisted recoveries.  ``--scope
all-missing`` also handles successful legacy recoveries: an existing source
event is backfilled into the result ledger, while a recovery with no source
event executes the missing post-selection transaction from its retained
single-candidate MI evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from mica.act_agent.trajectory_recorder import TrajectoryRecorder  # noqa: E402
from mica.critical_agent.critical_agent import AnalysisResult  # noqa: E402
from run_ca_rewind_loop import build_critical_agent, load_config  # noqa: E402


VALID_DECISIONS = {"NOPE", "UPDATE", "ADD"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def normalized_trajectory_sha256(path: Path) -> str:
    rows = load_rows(path)
    normalized = []
    for row in rows:
        row = dict(row)
        if row.get("record_type") == "meta":
            for key in ("trajectory_id", "started_at", "finished_at"):
                row.pop(key, None)
        else:
            for key in ("step_id", "timestamp"):
                row.pop(key, None)
        normalized.append(row)
    return hashlib.sha256(canonical_json(normalized).encode()).hexdigest()


def resolve_failure_trajectory(root: Path, row: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    task_id = str(row["task_id"])
    trajectory_id = str(row["trajectory_id"])
    exact = root / "work" / "trajectories" / f"{task_id}_{trajectory_id[:8]}.jsonl"
    if exact.is_file():
        return exact, {
            "mode": "exact_trajectory_id",
            "original_trajectory_id": trajectory_id,
            "normalized_trajectory_sha256": normalized_trajectory_sha256(exact),
        }

    candidates = sorted((root / "work" / "trajectories").glob(f"{task_id}_*.jsonl"))
    if len(candidates) < 2:
        raise RuntimeError(
            f"missing exact failure trajectory and fewer than two stable exports: {task_id}"
        )
    normalized = {normalized_trajectory_sha256(path) for path in candidates}
    if len(normalized) != 1:
        raise RuntimeError(f"replacement failure trajectories disagree: {task_id}")
    return candidates[0], {
        "mode": "stable_reexport_same_history",
        "original_trajectory_id": trajectory_id,
        "equivalent_export_count": len(candidates),
        "normalized_trajectory_sha256": next(iter(normalized)),
        "equivalent_export_paths": [str(path) for path in candidates],
    }


def selected_candidate(row: dict[str, Any]) -> dict[str, Any]:
    candidates = row.get("candidate_analyses") or []
    if candidates:
        selected = max(
            candidates,
            key=lambda item: float(item.get("selection_score") or 0.0),
        )
    else:
        successful_rounds = [
            item for item in (row.get("rounds") or [])
            if item.get("rewind_success") is True
        ]
        if len(successful_rounds) != 1:
            raise RuntimeError(
                f"missing retained candidate analyses and successful round: "
                f"{row.get('task_id')}"
            )
        successful_round = successful_rounds[0]
        selected = {
            "step_id": str(row.get("error_step_id") or ""),
            "step_index": int(row.get("error_step_index", -1)),
            "error_type": str(
                row.get("predicted_error_type")
                or row.get("error_type")
                or "other"
            ),
            "reason": str(row.get("locate_reason") or ""),
            "mi_doc_id": str((row.get("mi_doc_ids") or [""])[0]),
            "mi_confidence": 1.0,
            "is_significant": True,
            "probe_results": successful_round.get("probe_results") or {},
            "retrieved_skill_ids": list(row.get("retrieved_skill_ids") or []),
            "retrieved_skill_scores": list(row.get("retrieved_skill_scores") or []),
            "selection_score": 1.0,
            "retained_evidence_mode": "legacy_single_candidate_success_round",
        }
    if not selected.get("step_id") or int(selected.get("step_index", -1)) < 0:
        raise RuntimeError(f"retained error step is incomplete: {row.get('task_id')}")
    probes = selected.get("probe_results") or {}
    if not probes or any(
        metrics.get("_mock") is True or metrics.get("_approx") is True
        for metrics in probes.values()
        if isinstance(metrics, dict)
    ):
        raise RuntimeError(f"retained MI evidence is missing/non-formal: {row.get('task_id')}")
    return selected


def existing_source_commits(skills_dir: Path) -> dict[str, dict[str, Any]]:
    """Index already-persisted source events by recovered task ID."""
    indexed: dict[str, dict[str, Any]] = {}
    for path in sorted(skills_dir.glob("*/skill.json")):
        skill = json.loads(path.read_text(encoding="utf-8"))
        skill_id = str(skill.get("skill_id") or skill.get("id") or path.parent.name)
        for source in skill.get("source_cases") or []:
            task_id = str(source.get("task_id") or "")
            decision = str(source.get("training_event") or "").upper()
            if not task_id or decision not in VALID_DECISIONS:
                continue
            current = indexed.get(task_id)
            if current and (
                current["skill_id"] != skill_id or current["decision"] != decision
            ):
                raise RuntimeError(f"conflicting retained source events: {task_id}")
            indexed[task_id] = {
                "decision": decision,
                "skill_id": skill_id,
                "source_case": source,
                "skill_path": str(path),
            }
    return indexed


def semantic_pair(label: str, call, contract, max_attempts: int = 6):
    """Require two LLM calls with the same method-level contract.

    Free-form reports are not byte deterministic under tensor-parallel vLLM,
    even for greedy decoding with a fixed seed.  The experiment contract is the
    structured decision, not exact prose.  A serving response can occasionally
    be empty or malformed, so retry a bounded number of times and accept only
    after one contract has appeared twice.  Return a canonical member of that
    semantically equivalent pair while preserving every attempt for audit.
    """
    attempts: list[tuple[Any, Any, str]] = []
    matching: list[tuple[Any, Any, str]] | None = None
    for _ in range(max_attempts):
        value = call()
        encoded = value if isinstance(value, str) else canonical_json(value)
        item = (value, contract(value), encoded)
        attempts.append(item)
        peers = [candidate for candidate in attempts if candidate[1] == item[1]]
        if len(peers) >= 2:
            matching = peers[:2]
            break
    if matching is None:
        observed = [item[1] for item in attempts]
        raise RuntimeError(
            f"SEMANTIC_EQUIVALENCE_GATE_FAILED: {label}: "
            f"no repeated contract in {max_attempts} attempts: {observed!r}"
        )
    selected_item = min(matching, key=lambda item: item[2])
    selected = selected_item[0]
    hashes = [hashlib.sha256(item[2].encode()).hexdigest() for item in attempts]
    return selected, {
        "contract": matching[0][1],
        "output_sha256": hashes,
        "attempt_count": len(attempts),
        "matched_attempt_indices": [
            attempts.index(matching[0]), attempts.index(matching[1])
        ],
        "byte_identical": matching[0][2] == matching[1][2],
    }


def find_step(steps, step_index: int):
    matches = [step for step in steps if int(step.step_index) == int(step_index)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one trajectory step at index {step_index}, got {len(matches)}")
    return matches[0]


def result_row_sha256(row: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(row).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--backup-dir", required=True, type=Path)
    parser.add_argument(
        "--expected-cases",
        type=int,
        required=True,
        help="Fail-closed expected number of retained recoveries to backfill.",
    )
    parser.add_argument(
        "--source-model",
        required=True,
        help="Stable model ID recorded in the continuation manifest.",
    )
    parser.add_argument(
        "--scope",
        choices=("gt-missing", "all-missing"),
        default="all-missing",
        help="Select only retained GT successes or every successful row lacking a transaction.",
    )
    parser.add_argument(
        "--manifest-stem",
        default="incremental_all_recovered_skill_commit",
        help="Filename stem under the skills package logs directory.",
    )
    args = parser.parse_args()
    if args.expected_cases < 0:
        parser.error("--expected-cases must be non-negative")

    root = args.root.resolve()
    skills_dir = root / "skills"
    memory_dir = root / "memory"
    results_path = root / "work" / "training_results" / "results.jsonl"
    if args.backup_dir.exists():
        raise SystemExit(f"backup destination already exists: {args.backup_dir}")
    for required in (skills_dir, memory_dir, results_path, args.config, args.library):
        if not required.exists():
            raise SystemExit(f"missing required artifact: {required}")
    if (root / ".skills_training.owner").exists():
        raise SystemExit("skills writer owner directory still exists; refusing a concurrent commit")

    rows = load_rows(results_path)
    latest_index: dict[str, int] = {}
    for index, row in enumerate(rows):
        task_id = str(row.get("task_id") or "")
        if task_id:
            latest_index[task_id] = index
    latest = {task_id: rows[index] for task_id, index in latest_index.items()}
    recovered = {
        task_id for task_id, row in latest.items() if row.get("final_success") is True
    }
    supplementary = [
        row for row in latest.values()
        if row.get("final_success") is True
        and (
            args.scope == "all-missing"
            or row.get("ground_truth_assisted") is True
        )
        and row.get("skill_commit_decision") not in VALID_DECISIONS
    ]
    supplementary.sort(key=lambda row: latest_index[str(row["task_id"])])
    if len(supplementary) != args.expected_cases:
        raise SystemExit(
            f"expected {args.expected_cases} retained successful recoveries, "
            f"found {len(supplementary)}"
        )
    supplementary_ids = [str(row["task_id"]) for row in supplementary]
    retained_sources = existing_source_commits(skills_dir)

    for row in supplementary:
        rounds = row.get("rounds") or []
        successful_rounds = [item for item in rounds if item.get("rewind_success") is True]
        if len(successful_rounds) != 1:
            raise SystemExit(f"expected exactly one successful retained round: {row['task_id']}")
        recovery = Path(str(successful_rounds[0].get("new_trajectory_path") or ""))
        if not recovery.is_file():
            raise SystemExit(f"missing retained successful trajectory: {recovery}")
        if row.get("validation_protocol") != "official_instance_image_v1":
            raise SystemExit(f"non-official recovery protocol: {row['task_id']}")

    base_skills_sha = tree_sha256(skills_dir)
    base_results_sha = sha256_file(results_path)
    stage_dir = skills_dir.parent / f".skills.incremental-stage.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shutil.copytree(skills_dir, stage_dir)

    cfg = load_config(str(args.config))
    ca = build_critical_agent(
        cfg,
        str(stage_dir),
        str(args.library),
        enable_thinking=True,
        memory_dir=str(memory_dir),
        use_contrastive_memory=True,
        require_real_mi_hooks=False,
    )
    # Reconstruct the memory state at the continuation boundary.  The source
    # artifact already contains both successful recovery memories, so hide all
    # supplementary cases first and reintroduce each one after its ordered
    # commit.  Retrieval already excludes self-task entries.
    held_entries = {
        entry.task_id: entry
        for entry in ca.memory._entries
        if entry.task_id in set(supplementary_ids)
    }
    if set(held_entries) != set(supplementary_ids):
        raise SystemExit("retained successful recovery is missing from contrastive memory")
    ca.memory._entries = [
        entry for entry in ca.memory._entries if entry.task_id not in held_entries
    ]

    ledger: list[dict[str, Any]] = []
    for row in supplementary:
        task_id = str(row["task_id"])
        retained_source = retained_sources.get(task_id)
        if retained_source is not None:
            source_case = retained_source["source_case"]
            updated = dict(row)
            updated["skill_commit_decision"] = retained_source["decision"]
            updated["skill_commit_skill_id"] = retained_source["skill_id"]
            updated["skill_commit_error"] = ""
            updated["skill_commit_resume"] = {
                "schema_version": 1,
                "mode": "reconstructed_existing_source_transaction_v1",
                "act_rerun": False,
                "official_validation_rerun": False,
                "source_trajectory_path": source_case.get("source_trajectory_path"),
                "source_trajectory_sha256": source_case.get("source_trajectory_sha256"),
                "skill_path": retained_source["skill_path"],
                "committed_at": source_case.get("recorded_at")
                or source_case.get("history_date"),
            }
            rows[latest_index[task_id]] = updated
            ledger.append({
                "task_id": task_id,
                "decision": retained_source["decision"],
                "skill_id": retained_source["skill_id"],
                "source_trajectory_sha256": source_case.get(
                    "source_trajectory_sha256"
                ),
                "transaction_mode": "reconstructed_existing_source_transaction_v1",
                "act_rerun_count": 0,
                "official_validation_rerun_count": 0,
            })
            ca.memory._entries.append(held_entries[task_id])
            continue

        candidate = selected_candidate(row)
        recovery_round = next(
            item for item in row["rounds"] if item.get("rewind_success") is True
        )
        recovery_path = Path(str(recovery_round["new_trajectory_path"])).resolve()
        try:
            failure_path, reconstruction = resolve_failure_trajectory(root, row)
        except RuntimeError as exc:
            # A single migrated legacy case lost its exact failed export while
            # retaining the validated replay trajectory.  The replay begins at
            # the same persisted error step index and is sufficient for the
            # skill applicability context.  Record the fallback explicitly;
            # never pretend this is the original failure trajectory.
            failure_path = recovery_path
            reconstruction = {
                "mode": "successful_recovery_prefix_fallback_missing_failure_export",
                "original_trajectory_id": str(row.get("trajectory_id") or ""),
                "resolution_error": str(exc),
                "recovery_trajectory_sha256": sha256_file(recovery_path),
            }
        meta, steps = TrajectoryRecorder.load(str(failure_path))
        if meta.task_id != task_id:
            raise RuntimeError(f"failure trajectory task mismatch: {task_id}")
        target = find_step(steps, int(candidate["step_index"]))
        probes = candidate["probe_results"]
        mi_doc_id = str(candidate.get("mi_doc_id") or "")

        expected_significance = (
            bool(candidate.get("is_significant")),
            str(candidate.get("error_type") or "other"),
        )
        # Candidate analysis and significance already completed in the original
        # run.  Its free-form mechanism report was the only field not persisted,
        # while the selected candidate, root-cause reason, generated CA feedback,
        # MI document and real probe evidence were retained.  Reconstruct the
        # report from those immutable outputs instead of asking the LLM to
        # reclassify an already-frozen transaction boundary.
        report = "\n\n".join((
            f"Retained CA root-cause localization:\n{row.get('locate_reason') or ''}",
            f"Retained CA corrective feedback:\n{recovery_round.get('ca_feedback') or ''}",
            (
                "Retained selected MI evidence:\n"
                f"step_index={candidate.get('step_index')}; "
                f"error_type={candidate.get('error_type')}; "
                f"mi_doc_id={mi_doc_id}; "
                f"mi_confidence={candidate.get('mi_confidence')}; "
                f"is_significant={candidate.get('is_significant')}\n"
                f"probe_results={canonical_json(probes)}"
            ),
            (
                "Verified recovery outcome:\n"
                f"ground_truth_assisted={str(bool(row.get('ground_truth_assisted'))).lower()}; "
                f"validation_protocol={row.get('validation_protocol')}; "
                "final_success=true"
            ),
        ))
        mechanism_gate = {
            "contract": expected_significance,
            "mode": "reconstructed_from_persisted_post_selection_outputs",
            "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
            "probe_results_sha256": hashlib.sha256(canonical_json(probes).encode()).hexdigest(),
            "locate_reason_sha256": hashlib.sha256(
                str(row.get("locate_reason") or "").encode()
            ).hexdigest(),
            "ca_feedback_sha256": hashlib.sha256(
                str(recovery_round.get("ca_feedback") or "").encode()
            ).hexdigest(),
        }

        step_context = ca._get_step_context(steps, target.step_id)
        error_type = str(candidate.get("error_type") or row.get("predicted_error_type") or "other")
        proposal, proposal_gate = semantic_pair(
            f"{task_id}:skill_proposal",
            lambda: ca._check_skill_applicability(
                meta,
                step_context,
                ca.skills.get_index_content(level=1),
                error_type=error_type,
            ),
            lambda value: (
                str(value.get("decision") or ""),
                str(value.get("applicable_skill_id") or ""),
            ),
        )
        decision = str(proposal.get("decision") or "")
        skill_id = proposal.get("applicable_skill_id")
        if decision not in VALID_DECISIONS:
            raise RuntimeError(f"invalid skill proposal after normalization: {task_id}: {proposal}")

        analysis = AnalysisResult(
            trajectory_id=str(row["trajectory_id"]),
            error_step_id=str(candidate["step_id"]),
            predicted_step_id=str(candidate["step_id"]),
            predicted_error_type=error_type,
            mechanism_explanation=report,
            quantitative_evidence=[
                f"{name}={canonical_json(metrics)}" for name, metrics in sorted(probes.items())
            ],
            confidence=float(candidate.get("mi_confidence") or 0.0),
            skill_used=str(skill_id) if skill_id else None,
            skill_decision=decision,
            skill_reasoning=str(proposal.get("reasoning") or ""),
            tracer_mistake_reason=str(row.get("locate_reason") or ""),
            probe_results=probes,
            retrieved_skill_ids=list(candidate.get("retrieved_skill_ids") or []),
            retrieved_skill_scores=list(candidate.get("retrieved_skill_scores") or []),
            mi_doc_ids=[mi_doc_id] if mi_doc_id else [],
            candidate_analyses=list(row.get("candidate_analyses") or []),
        )

        recovery_sha = sha256_file(recovery_path)
        source_case = {
            "schema_version": 2,
            "task_id": task_id,
            "trajectory_id": str(row["trajectory_id"]),
            "source_trajectory_path": str(recovery_path),
            "source_trajectory_sha256": recovery_sha,
            "source_failure_trajectory_path": str(failure_path.resolve()),
            "source_failure_trajectory_sha256": sha256_file(failure_path),
            "training_event": decision,
            "recovery_round": int(recovery_round.get("round_num") or 1),
            "validation_protocol": str(row["validation_protocol"]),
            "ground_truth_assisted": bool(row.get("ground_truth_assisted")),
            "ground_truth_sha256": str(row.get("ground_truth_sha256") or ""),
            "resume_mode": "retained_recovery_post_selection_skill_transaction_v2",
            "result_row_sha256_before_commit": result_row_sha256(row),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

        original_summarizer = ca._summarize_new_skill
        if decision == "ADD":
            add_input = {
                "decision": "ADD",
                "applicable_skill_id": None,
                "reasoning": analysis.skill_reasoning,
                "triggered_by_error_type": error_type,
                "required_probe_names": sorted(probes),
            }
            skill_payload, add_summary_gate = semantic_pair(
                f"{task_id}:add_summary",
                lambda: ca._summarize_new_skill(add_input, report),
                lambda value: (
                    tuple(sorted(
                        str(item)
                        for item in (value or {}).get("applicable_error_types", [])
                    )),
                    tuple(sorted(
                        str(item) for item in (value or {}).get("tool_calls", [])
                    )),
                    bool(str((value or {}).get("analysis_procedure") or "").strip()),
                    bool(str((value or {}).get("success_criteria") or "").strip()),
                ),
            )
            if not skill_payload:
                raise RuntimeError(f"empty deterministic ADD payload: {task_id}")
            ca._summarize_new_skill = lambda *_args, _payload=skill_payload, **_kwargs: _payload
        else:
            add_summary_gate = None

        try:
            commit = ca.commit_training_outcome(
                analysis,
                recovered=True,
                observation=(
                    "Retained successful recovery already passed "
                    f"{row['validation_protocol']}; Act and official validation were not rerun."
                ),
                source_case=source_case,
            )
        finally:
            ca._summarize_new_skill = original_summarizer
        committed_decision = str(commit.get("decision") or "")
        committed_skill_id = str(commit.get("skill_id") or "")
        if committed_decision != decision or not committed_skill_id:
            raise RuntimeError(f"skill transaction mismatch: {task_id}: {commit}")

        updated = dict(row)
        updated["analysis_proposal"] = asdict(analysis)
        updated["error_step_index"] = int(candidate["step_index"])
        updated["error_step_id"] = str(candidate["step_id"])
        updated["predicted_error_type"] = error_type
        updated["skill_commit_decision"] = committed_decision
        updated["skill_commit_skill_id"] = committed_skill_id
        updated["skill_commit_error"] = ""
        updated["skill_commit_resume"] = {
            "schema_version": 1,
            "mode": "retained_recovery_post_selection_skill_transaction_v2",
            "act_rerun": False,
            "official_validation_rerun": False,
            "cached_candidate_selection": True,
            "cached_real_mi_probes": True,
            "determinism_gate": "two matching contracts within at most six calls",
            "llm_seed": 42,
            "failure_trajectory_reconstruction": reconstruction,
            "source_trajectory_sha256": recovery_sha,
            "committed_at": source_case["recorded_at"],
        }
        rows[latest_index[task_id]] = updated
        ledger.append({
            "task_id": task_id,
            "decision": committed_decision,
            "skill_id": committed_skill_id,
            "source_trajectory_sha256": recovery_sha,
            "failure_trajectory_reconstruction": reconstruction,
            "analysis_report_sha256": hashlib.sha256(report.encode()).hexdigest(),
            "proposal_sha256": hashlib.sha256(canonical_json(proposal).encode()).hexdigest(),
            "semantic_equivalence_gates": {
                "mechanism": mechanism_gate,
                "skill_proposal": proposal_gate,
                "add_summary": add_summary_gate,
            },
            "transaction_mode": "retained_recovery_post_selection_skill_transaction_v2",
            "committed_at": source_case["recorded_at"],
        })
        ca.memory._entries.append(held_entries[task_id])

    final_skills_sha = tree_sha256(stage_dir)
    results_content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    final_results_sha = hashlib.sha256(results_content.encode()).hexdigest()
    manifest = {
        "schema_version": 1,
        "mode": (
            "incremental_from_completed_skills_retained_recovery_transaction"
            if args.scope == "all-missing"
            else "incremental_from_completed_skills_retained_gt_transaction"
        ),
        "root": str(root),
        "backup_dir": str(args.backup_dir.resolve()),
        "source_model": args.source_model,
        "base_skills_sha256": base_skills_sha,
        "final_skills_sha256": final_skills_sha,
        "base_results_sha256": base_results_sha,
        "final_results_sha256": final_results_sha,
        "seed_recovered_ids": sorted(recovered - set(supplementary_ids)),
        "supplementary_recovered_ids": supplementary_ids,
        "supplementary_commit_count": len(ledger),
        "reconstructed_existing_commit_count": sum(
            item.get("transaction_mode")
            == "reconstructed_existing_source_transaction_v1"
            for item in ledger
        ),
        "executed_missing_commit_count": sum(
            item.get("transaction_mode")
            == "retained_recovery_post_selection_skill_transaction_v2"
            for item in ledger
        ),
        "act_rerun_count": 0,
        "official_validation_rerun_count": 0,
        "determinism_gate": (
            "two matching semantic contracts within at most six calls per "
            "LLM-derived phase with temperature=0 seed=42; all attempt hashes retained"
        ),
        "commits": ledger,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    args.backup_dir.mkdir(parents=True)
    backup_skills = args.backup_dir / "skills_before"
    backup_results = args.backup_dir / "results_before.jsonl"
    backup_manifest = args.backup_dir / "incremental_commit_manifest.json"
    shutil.copy2(results_path, backup_results)
    atomic_write(backup_manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    swapped = False
    try:
        os.replace(skills_dir, backup_skills)
        os.replace(stage_dir, skills_dir)
        swapped = True
        atomic_write(results_path, results_content)
        logs = root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        atomic_write(
            logs / f"{args.manifest_stem}.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
        atomic_write(
            logs / f"{args.manifest_stem}.jsonl",
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in ledger),
        )
    except Exception:
        if swapped:
            failed_skills = skills_dir.parent / f".skills.failed-commit.{os.getpid()}"
            if skills_dir.exists():
                os.replace(skills_dir, failed_skills)
            os.replace(backup_skills, skills_dir)
            shutil.copy2(backup_results, results_path)
        raise

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
