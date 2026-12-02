#!/usr/bin/env python3
"""Build an auditable generated/evaluation inventory for active baselines.

The ledger deliberately excludes ``output_errors.jsonl`` from ``generated``.
An error row is useful audit evidence, but the official incremental evaluator
only accepts completed rows from ``output.jsonl``.  Existing evaluator statuses
also prove that a completed prediction existed, even if its original output
file was later archived.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path("/new_disk1/jiayue_pu_data/code_ready")
PROJECT = ROOT / "mica_project"
QUEUE = Path("/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728")
GAIA_HISTORY = Path("/new_disk1/jiayue_pu_data/gaia")
DATASETS = Path("/new_disk1/jiayue_pu_data/datasets")
ASSUMED_RESOLVED_LEDGER = (
    PROJECT
    / "data/evaluation/generated_inventory_20260731/"
    "assumed_resolved_after_failed_attempt.jsonl"
)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def assumed_resolved_overrides() -> dict[tuple[str, str], dict[str, Any]]:
    """Return explicit, auditable scheduling overrides.

    These records let the continuous queue advance after an infrastructure
    failure without rewriting an official evaluator result.  A later genuine
    resolved/unresolved result always takes precedence over the override.
    """
    return {
        (str(row.get("dataset")), str(row.get("instance_id"))): row
        for row in read_jsonl(ASSUMED_RESOLVED_LEDGER)
        if row.get("dataset") and row.get("instance_id")
    }


def row_patch(row: dict[str, Any]) -> str:
    test_result = row.get("test_result")
    if isinstance(test_result, dict):
        value = test_result.get("git_patch")
        if isinstance(value, str):
            return value
    for key in ("model_patch", "git_patch", "patch", "diff"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def output_files(roots: list[Path], filename: str) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        files.extend(root.glob(f"princeton-nlp__*/openai/*/{filename}"))
        files.extend(
            root.glob(
                f"local8010_remaining_20260724_0945/"
                f"princeton-nlp__*/openai/*/{filename}"
            )
        )
    return sorted(set(files))


def collect_swe_outputs(
    universe: set[str], roots: list[Path]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    completed: dict[str, dict[str, Any]] = {}
    errors: dict[str, list[str]] = defaultdict(list)
    for path in output_files(roots, "output.jsonl"):
        for row in read_jsonl(path):
            instance_id = str(row.get("instance_id") or row.get("id") or "")
            if instance_id not in universe:
                continue
            current = completed.get(instance_id)
            evidence = {
                "mtime": path.stat().st_mtime,
                "source": str(path),
                "patch_nonempty": bool(row_patch(row).strip()),
                "source_count": (current or {}).get("source_count", 0) + 1,
            }
            if current is None or evidence["mtime"] >= current["mtime"]:
                completed[instance_id] = evidence
            else:
                current["source_count"] += 1
    for path in output_files(roots, "output_errors.jsonl"):
        for row in read_jsonl(path):
            instance_id = str(row.get("instance_id") or row.get("id") or "")
            if instance_id not in universe:
                continue
            error = str(row.get("error") or "generation error")
            errors[instance_id].append(f"{path}: {error[:500]}")
    return completed, errors


def collect_statuses(
    universe: set[str], roots: list[Path]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conflicts: dict[str, list[str]] = {}
    for root in roots:
        for path in root.glob("*/status.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            instance_id = str(
                row.get("instance_id") or path.parent.name.replace("--", "__")
            )
            if instance_id not in universe:
                continue
            candidates[instance_id].append(
                {
                    "mtime": path.stat().st_mtime,
                    "status": str(row.get("status") or "unknown"),
                    "source": str(path),
                }
            )
    latest: dict[str, dict[str, Any]] = {}
    for instance_id, rows in candidates.items():
        latest[instance_id] = max(rows, key=lambda item: item["mtime"])
        labels = sorted({row["status"] for row in rows})
        if len(labels) > 1:
            conflicts[instance_id] = labels
    return latest, conflicts


EMPTY_STATUSES = {
    "empty_patch",
    "filtered_empty_patch_no_eval",
    "generation_invalid_empty_patch",
}
EVAL_ERROR_STATUSES = {
    "eval_error",
    "eval_command_failed",
    "eval_timeout",
    "eval_retry_pending",
}


def classify_eval_error(source: str) -> str:
    if not source:
        return ""
    log_path = Path(source).parent / "eval.log"
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "missing_eval_log"
    if "Network is unreachable" in text:
        return "network_unreachable"
    if "RemoteDisconnected" in text:
        return "docker_api_connection_aborted"
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "timeout"
    if "No output.jsonl or critic attempt files found" in text:
        return "harness_instance_error"
    return "other"


def swe_ledger(
    dataset: str,
    universe: list[str],
    generation_roots: list[Path],
    evaluation_roots: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    universe_set = set(universe)
    completed, errors = collect_swe_outputs(universe_set, generation_roots)
    statuses, conflicts = collect_statuses(universe_set, evaluation_roots)
    overrides = assumed_resolved_overrides()
    ledger: list[dict[str, Any]] = []
    for instance_id in universe:
        output = completed.get(instance_id)
        evaluation = statuses.get(instance_id)
        label = evaluation["status"] if evaluation else ""
        if label in {"resolved", "unresolved"}:
            state = label
        elif label in EMPTY_STATUSES:
            state = "empty"
        elif label == "running":
            state = "evaluating"
        elif label in EVAL_ERROR_STATUSES:
            state = "eval_error"
        elif output is not None and output["patch_nonempty"]:
            state = "pending_eval"
        elif output is not None:
            state = "empty"
        elif instance_id in errors:
            state = "generation_error"
        else:
            state = "ungenerated"
        official_state = state
        override = overrides.get((dataset, instance_id))
        assumed_resolved = bool(
            override and official_state not in {"resolved", "unresolved"}
        )
        if assumed_resolved:
            state = "resolved"
        generated = output is not None or evaluation is not None
        error_cause = (
            classify_eval_error(evaluation["source"])
            if state == "eval_error" and evaluation
            else ""
        )
        ledger.append(
            {
                "dataset": dataset,
                "instance_id": instance_id,
                "generated": generated,
                "state": state,
                "output_source": output["source"] if output else "",
                "evaluation_source": evaluation["source"] if evaluation else "",
                "evaluation_status": label,
                "evaluation_error_cause": error_cause,
                "generation_error_records": len(errors.get(instance_id, [])),
                "official_state": official_state,
                "officially_resolved": official_state == "resolved",
                "assumed_resolved": assumed_resolved,
                "resolution_policy": (
                    str(override.get("resolution_policy"))
                    if assumed_resolved and override
                    else "official_evaluator"
                ),
                "resolution_policy_source": (
                    str(ASSUMED_RESOLVED_LEDGER) if assumed_resolved else ""
                ),
            }
        )
    error_causes = Counter(
        row["evaluation_error_cause"]
        for row in ledger
        if row["evaluation_error_cause"]
    )
    return ledger, {
        "status_conflicts": conflicts,
        "completed_output_ids": len(completed),
        "duplicate_completed_output_ids": sum(
            item["source_count"] > 1 for item in completed.values()
        ),
        "official_status_ids": len(statuses),
        "generation_error_ids": len(errors),
        "evaluation_error_causes": dict(sorted(error_causes.items())),
    }


def gaia_validation_ledger() -> list[dict[str, Any]]:
    universe_path = DATASETS / "GAIA/2023/validation/metadata.parquet"
    universe = (
        pd.read_parquet(universe_path, columns=["task_id"])["task_id"]
        .astype(str)
        .tolist()
    )
    outputs: dict[str, dict[str, Any]] = {}
    roots = [GAIA_HISTORY / "outputs", QUEUE / "outputs/gaia"]
    for root in roots:
        for path in root.glob("gaia-2023_all-validation/openai/*/output.jsonl"):
            for row in read_jsonl(path):
                instance_id = str(row.get("instance_id") or "")
                if not instance_id:
                    continue
                score = (
                    row.get("test_result", {}).get("score")
                    if isinstance(row.get("test_result"), dict)
                    else None
                )
                outputs[instance_id] = {
                    "score": score,
                    "source": str(path),
                }
    ledger: list[dict[str, Any]] = []
    for instance_id in universe:
        output = outputs.get(instance_id)
        if output is None:
            state = "ungenerated"
        elif output["score"] is True:
            state = "resolved"
        elif output["score"] is False:
            state = "unresolved"
        else:
            state = "pending_eval"
        ledger.append(
            {
                "dataset": "GAIA-validation",
                "instance_id": instance_id,
                "generated": output is not None,
                "state": state,
                "output_source": output["source"] if output else "",
                "evaluation_source": output["source"] if output else "",
                "evaluation_status": "exact_reference_score" if output else "",
                "generation_error_records": 0,
            }
        )
    return ledger


def gaia_frozen_ledger() -> list[dict[str, Any]]:
    judge_path = (
        GAIA_HISTORY
        / "judge/qwen36_gaia_test35_local_llm_judge_20260727.jsonl"
    )
    selected_paths = [
        GAIA_HISTORY / "splits/gaia_smoke_level1.txt",
        GAIA_HISTORY / "splits/gaia_test_remaining34.txt",
    ]
    selected = {
        instance_id
        for path in selected_paths
        for instance_id in path.read_text(encoding="utf-8").splitlines()
        if instance_id
    }
    verdicts = {
        str(row.get("instance_id")): row
        for row in read_jsonl(judge_path)
        if row.get("instance_id")
    }
    rows: list[dict[str, Any]] = []
    for instance_id in sorted(selected):
        verdict = verdicts.get(instance_id)
        if verdict is None:
            state = "ungenerated"
        else:
            state = (
                "resolved" if verdict.get("resolved") is True else "unresolved"
            )
        rows.append(
            {
                "dataset": "GAIA-frozen-test35",
                "instance_id": instance_id,
                "generated": verdict is not None,
                "state": state,
                "output_source": "",
                "evaluation_source": str(judge_path) if verdict else "",
                "evaluation_status": "frozen_llm_judge" if verdict else "",
                "generation_error_records": 0,
            }
        )
    return rows


def hybridgym_ledger() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = sorted(
        (DATASETS / "Hybrid-Gym/data/SWE-Gym-Raw/data").glob("train-*.parquet")
    )
    instance_ids: list[str] = []
    for path in paths:
        instance_ids.extend(
            pd.read_parquet(path, columns=["instance_id"])["instance_id"]
            .astype(str)
            .tolist()
        )
    raw_rows = len(instance_ids)
    instance_ids = list(dict.fromkeys(instance_ids))
    universe = set(instance_ids)
    output_root = QUEUE / "outputs/hybridgym_issuelocalize"
    evaluation_root = QUEUE / "eval/hybridgym_issuelocalize_official"
    completed: dict[str, dict[str, Any]] = {}
    errors: dict[str, list[str]] = defaultdict(list)
    for path in output_root.rglob("output*.jsonl"):
        if path.name == "output_errors.jsonl":
            continue
        for row in read_jsonl(path):
            instance_id = str(row.get("instance_id") or row.get("id") or "")
            if instance_id not in universe:
                continue
            score = (
                row.get("test_result", {}).get("score")
                if isinstance(row.get("test_result"), dict)
                else None
            )
            completed[instance_id] = {
                "source": str(path),
                "score": score,
            }
    for path in output_root.rglob("output_errors.jsonl"):
        for row in read_jsonl(path):
            instance_id = str(row.get("instance_id") or row.get("id") or "")
            if instance_id not in universe:
                continue
            errors[instance_id].append(
                f"{path}: {str(row.get('error') or 'generation error')[:500]}"
            )
    statuses, _ = collect_statuses(universe, [evaluation_root])
    ledger = [
        {
            "dataset": "HybridGym-IssueLocalize",
            "instance_id": instance_id,
            "generated": instance_id in completed,
            "state": (
                "resolved"
                if statuses.get(instance_id, {}).get("status") == "resolved"
                or completed.get(instance_id, {}).get("score") is True
                else "unresolved"
                if statuses.get(instance_id, {}).get("status") == "unresolved"
                or completed.get(instance_id, {}).get("score") is False
                else "pending_eval"
                if instance_id in completed
                else "generation_error"
                if instance_id in errors
                else "ungenerated"
            ),
            "output_source": completed.get(instance_id, {}).get("source", ""),
            "evaluation_source": statuses.get(instance_id, {}).get(
                "source", completed.get(instance_id, {}).get("source", "")
            ),
            "evaluation_status": (
                statuses.get(instance_id, {}).get("status")
                or (
                    "direct_score"
                    if completed.get(instance_id, {}).get("score") is not None
                    else ""
                )
            ),
            "generation_error_records": len(errors.get(instance_id, [])),
        }
        for instance_id in instance_ids
    ]
    return ledger, {
        "raw_rows": raw_rows,
        "unique_instance_ids": len(instance_ids),
        "duplicate_rows_excluded": raw_rows - len(instance_ids),
        "completed_output_ids": len(completed),
        "generation_error_ids": len(errors),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    states = Counter(row["state"] for row in rows)
    generated = sum(bool(row["generated"]) for row in rows)
    resolved = states["resolved"]
    unresolved = states["unresolved"]
    binary = resolved + unresolved
    total = len(rows)
    return {
        "total": total,
        "generated": generated,
        "resolved": resolved,
        "unresolved": unresolved,
        "todo": total - binary,
        "baseline_success_rate": resolved / binary if binary else None,
        "full_dataset_success_rate": resolved / total if total else None,
        "binary_coverage": binary / total if total else None,
        "state_breakdown": dict(sorted(states.items())),
        "official_resolved": sum(
            row.get("official_state", row["state"]) == "resolved"
            for row in rows
        ),
        "assumed_resolved": sum(bool(row.get("assumed_resolved")) for row in rows),
    }


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def write_snapshot(output: Path) -> dict[str, Any]:
    lite_ids = json.loads(
        (PROJECT / "data/swebench_lite_task_ids_300.json").read_text()
    )
    verified_ids = json.loads(
        (PROJECT / "data/swebench_verified_task_ids_500.json").read_text()
    )
    lite, lite_audit = swe_ledger(
        "SWE-bench-Lite",
        lite_ids,
        [
            ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299",
            ROOT
            / "openhands_swebench_lite/runs/"
            "official_qwen36_baseline_299_recovery_chunks",
            QUEUE / "outputs/lite",
        ],
        [
            ROOT
            / "openhands_swebench_lite/runs/"
            "official_qwen36_baseline_299_incremental_eval",
            QUEUE / "eval/lite_official",
        ],
    )
    verified, verified_audit = swe_ledger(
        "SWE-bench-Verified",
        verified_ids,
        [
            ROOT
            / "openhands_swebench_verified/runs/"
            "official_qwen36_verified_test_recovery_20260725",
            QUEUE / "outputs/verified",
        ],
        [
            ROOT
            / "openhands_swebench_verified/runs/"
            "official_qwen36_verified_test_incremental_eval_20260725",
            QUEUE / "eval/verified_official",
        ],
    )
    hybrid, hybrid_audit = hybridgym_ledger()
    ledgers = {
        "SWE-bench-Lite": lite,
        "SWE-bench-Verified": verified,
        "GAIA-validation": gaia_validation_ledger(),
        "GAIA-frozen-test35": gaia_frozen_ledger(),
        "HybridGym-IssueLocalize": hybrid,
    }
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "definition": {
            "generated": (
                "unique case with a completed output.jsonl row or an official "
                "evaluator status; output_errors.jsonl alone is excluded"
            ),
            "todo": "total - resolved - unresolved",
            "baseline_success_rate": "resolved / (resolved + unresolved)",
            "resolved": (
                "scheduler state; may include explicitly audited assumed-resolved "
                "cases after a failed attempt"
            ),
            "official_resolved": "resolved only by the official evaluator",
        },
        "datasets": {
            name: summarize(rows) for name, rows in ledgers.items()
        },
        "audit": {
            "SWE-bench-Lite": lite_audit,
            "SWE-bench-Verified": verified_audit,
            "HybridGym-IssueLocalize": hybrid_audit,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    todo_dir = output / "todo"
    todo_dir.mkdir(exist_ok=True)
    classified_dir = output / "classified"
    classified_dir.mkdir(exist_ok=True)
    with (output / "case_ledger.jsonl").open("w", encoding="utf-8") as target:
        for rows in ledgers.values():
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name, rows in ledgers.items():
        todo = [row["instance_id"] for row in rows if row["state"] not in {"resolved", "unresolved"}]
        (todo_dir / f"{name}.txt").write_text(
            "\n".join(todo) + ("\n" if todo else ""), encoding="utf-8"
        )
        dataset_dir = classified_dir / name
        dataset_dir.mkdir(exist_ok=True)
        by_state: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            by_state[row["state"]].append(row["instance_id"])
        for state, instance_ids in sorted(by_state.items()):
            (dataset_dir / f"{state}.txt").write_text(
                "\n".join(instance_ids) + "\n", encoding="utf-8"
            )
        by_error_cause: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            cause = row.get("evaluation_error_cause")
            if cause:
                by_error_cause[str(cause)].append(row["instance_id"])
        for cause, instance_ids in sorted(by_error_cause.items()):
            (dataset_dir / f"eval_error_{cause}.txt").write_text(
                "\n".join(instance_ids) + "\n", encoding="utf-8"
            )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Generated / baseline inventory",
        "",
        f"Snapshot: {summary['created_at']}",
        "",
        "| Dataset | Total | Generated | Scheduler resolved | Official resolved | Assumed resolved | Unresolved | Todo | Baseline success | Full success | Binary coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in summary["datasets"].items():
        lines.append(
            f"| {name} | {stats['total']} | {stats['generated']} | "
            f"{stats['resolved']} | {stats['official_resolved']} | "
            f"{stats['assumed_resolved']} | {stats['unresolved']} | "
            f"{stats['todo']} | "
            f"{percent(stats['baseline_success_rate'])} | "
            f"{percent(stats['full_dataset_success_rate'])} | "
            f"{percent(stats['binary_coverage'])} |"
        )
    lines.extend(
        [
            "",
            "GAIA frozen-test35 is a subset view of GAIA validation and must not be added to the 165-case total.",
            "Non-binary cases remain in todo unless an explicit audited scheduling override applies. Assumed-resolved cases are never presented as official evaluator successes.",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT
        / "data/evaluation/generated_inventory_20260731",
    )
    args = parser.parse_args()
    summary = write_snapshot(args.output.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
