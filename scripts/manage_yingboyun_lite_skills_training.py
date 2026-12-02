#!/usr/bin/env python3
"""Prepare, audit, and freeze Yingboyun's model-specific Lite skills training.

The workflow is intentionally fail closed:

* the official 300-case evaluation must be binary-complete for both models;
* only the frozen Lite train150 is exported, with zero held-out overlap;
* each trajectory comes from the exact base/rerun source selected by the final
  prediction provenance and receives the official evaluator's binary outcome;
* reference patches are not written to trajectory or memory artifacts; they
  remain in the separately supplied task metadata for the guarded locator-only
  retry implemented by ``run_ca_rewind_loop.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROTOCOL_ID = "frozen_four_dataset_protocol_20260816_lite150_correction_20260820"
TRAIN_SHA256 = "8fafd69b0ee540d442d912580870e895c79e3496bb5a68aeafc15e9b1c56b5cc"
TEST_SHA256 = "3b24c2d079c9b6b9dec90637ec73d8499d7fa239a6c313a65342a62a81c61faa"
VALIDATION_PROTOCOL = "official_instance_image_v1"
SETUP_FILES_TO_REMOVE = {"pyproject.toml", "tox.ini", "setup.py"}
TERMINAL_GENERATION_FAILURE = "terminal_generation_failure"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_bytes(data)
    temporary.replace(path)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_write(
        path,
        (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def stable_write(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f"refusing to drift an existing frozen input: {path}")
    if not path.exists():
        atomic_write(path, data)


def stable_json(path: Path, payload: Any) -> None:
    stable_write(
        path,
        (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def read_ids(path: Path, expected: int) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != expected or len(ids) != len(set(ids)):
        raise ValueError(f"expected {expected} unique IDs: {path}")
    return ids


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object row at {path}:{line_number}")
        rows.append(value)
    return rows


def index_unique(rows: list[dict[str, Any]], key: str, expected: int) -> dict[str, dict[str, Any]]:
    result = {str(row.get(key) or ""): row for row in rows}
    if "" in result or len(rows) != expected or len(result) != expected:
        raise ValueError(f"expected {expected} unique {key} rows")
    return result


def remove_setup_files(patch: str) -> str:
    matches = list(re.finditer(r"^diff --git [^\n]*\n", patch, flags=re.MULTILINE))
    if not matches:
        return patch
    kept: list[str] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(patch)
        block = patch[match.start() : end]
        header = block.split("\n", 1)[0]
        parsed = re.match(r"diff --git a/(.+) b/(.+)", header)
        if parsed and ({parsed.group(1), parsed.group(2)} & SETUP_FILES_TO_REMOVE):
            continue
        kept.append(block)
    return "".join(kept)


def row_patch(row: dict[str, Any]) -> str:
    result = row.get("test_result") or {}
    patch = str(result.get("git_patch") or "") if isinstance(result, dict) else ""
    return remove_setup_files(patch or str(row.get("model_patch") or ""))


def source_row(source: Path, instance_id: str, expected_patch: str) -> tuple[dict[str, Any], Path]:
    candidates: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(source.glob("generation/**/output*.jsonl")):
        for row in read_jsonl(path):
            if row.get("instance_id") == instance_id and row.get("error") is None:
                candidates.append((path, row))
    for path, row in reversed(candidates):
        if row_patch(row) == expected_patch:
            return row, path
    raise ValueError(
        f"no successful OpenHands history matches the frozen prediction for "
        f"{instance_id}: source={source} candidates={len(candidates)}"
    )


def archived_terminal_failure_row(
    history_root: Path, instance_id: str
) -> tuple[dict[str, Any], Path, Path]:
    """Recover exact events omitted from an errored OpenHands output row.

    The durable failed-rerun worker archives the conversation database even
    when OpenHands emits an empty ``output.jsonl`` and an ``output_errors`` row
    with no embedded history.  Only the conversation ID named by that error row
    is accepted; no log parsing, event synthesis, or cross-attempt mixing is
    permitted.
    """
    case_root = history_root / "cases" / instance_id
    candidates: list[tuple[Path, dict[str, Any], Path, str]] = []
    for row_path in sorted(case_root.glob("attempt-*/generation/**/output_errors.jsonl")):
        for row in read_jsonl(row_path):
            if row.get("instance_id") != instance_id or not row.get("error"):
                continue
            match = re.search(r"\bid=([0-9a-fA-F-]{32,36})\b", str(row["error"]))
            if not match:
                continue
            archive = row_path.parent / "conversations" / f"{instance_id}.tar.gz"
            if archive.is_file():
                candidates.append(
                    (row_path, row, archive, match.group(1).replace("-", "").lower())
                )
    for row_path, row, archive, conversation_id in reversed(candidates):
        prefix = f"workspace/conversations/{conversation_id}/events/"
        events: list[tuple[int, dict[str, Any]]] = []
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle.getmembers():
                if not (
                    member.isfile()
                    and member.name.startswith(prefix)
                    and member.name.endswith(".json")
                ):
                    continue
                sequence = re.search(r"/event-(\d+)-", member.name)
                if not sequence:
                    continue
                payload = bundle.extractfile(member)
                if payload is None:
                    continue
                event = json.load(payload)
                if not isinstance(event, dict):
                    raise ValueError(f"non-object archived event: {archive}:{member.name}")
                events.append((int(sequence.group(1)), event))
        events.sort(key=lambda item: item[0])
        history = [event for _, event in events]
        if not any(
            event.get("kind") == "ActionEvent" and event.get("source") == "agent"
            for event in history
        ):
            continue
        recovered = dict(row)
        recovered["history"] = history
        return recovered, row_path, archive
    raise ValueError(
        f"no exact archived terminal-failure conversation for {instance_id}: "
        f"history_root={history_root} candidates={len(candidates)}"
    )


def content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        return str(value or "")
    content = value.get("content")
    if isinstance(content, list):
        values: list[str] = []
        for item in content:
            if isinstance(item, dict):
                values.append(str(item.get("text") or item.get("content") or ""))
            else:
                values.append(str(item))
        return "\n".join(values)
    return str(value.get("text") or value.get("error") or json.dumps(value, ensure_ascii=False))


def observations(history: list[dict[str, Any]]) -> dict[str, str]:
    values: dict[str, list[str]] = defaultdict(list)
    for event in history:
        tool_call_id = str(event.get("tool_call_id") or "")
        if not tool_call_id:
            continue
        if event.get("kind") == "ObservationEvent":
            text = content_text(event.get("observation"))
        elif event.get("kind") == "AgentErrorEvent":
            text = str(event.get("error") or "")
        else:
            continue
        if text:
            values[tool_call_id].append(text)
    return {key: "\n".join(parts) for key, parts in values.items()}


def thought_text(event: dict[str, Any]) -> str:
    values: list[str] = []
    reasoning = event.get("reasoning_content")
    if reasoning:
        values.append(str(reasoning))
    for item in event.get("thought") or []:
        if isinstance(item, dict) and item.get("text"):
            values.append(str(item["text"]))
        elif item:
            values.append(str(item))
    return "\n".join(values)


def make_trajectory(
    *,
    model_key: str,
    model_path: str,
    task: dict[str, Any],
    row: dict[str, Any],
    prediction: dict[str, Any],
    official_status: dict[str, Any],
    source_path: Path,
    source_row_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    task_id = str(task["instance_id"])
    history = list(row.get("history") or [])
    if not history:
        raise ValueError(f"empty source history: {task_id}")
    outcome = str(official_status.get("status") or "")
    if outcome not in {"resolved", "unresolved"}:
        raise ValueError(f"non-binary official status for {task_id}: {outcome}")
    success = outcome == "resolved"
    patch = str(prediction.get("model_patch") or "")
    identity_payload = json.dumps(
        {
            "model_key": model_key,
            "task_id": task_id,
            "source": str(source_path),
            "source_row_sha256": sha256_file(source_row_path),
            "prediction_sha256": sha256_bytes(
                json.dumps(prediction, sort_keys=True).encode("utf-8")
            ),
        },
        sort_keys=True,
    ).encode("utf-8")
    trajectory_id = sha256_bytes(identity_payload)[:32]
    timestamp_values = [str(event.get("timestamp") or "") for event in history]
    timestamps = [value for value in timestamp_values if value]
    started_at = timestamps[0] if timestamps else ""
    finished_at = timestamps[-1] if timestamps else ""
    records: list[dict[str, Any]] = [
        {
            "record_type": "meta",
            "trajectory_id": trajectory_id,
            "task_id": task_id,
            "task_description": str(task.get("problem_statement") or row.get("instruction") or ""),
            "benchmark": "swebench_official_openhands",
            "started_at": started_at,
            "finished_at": finished_at,
            "success": success,
            "total_steps": 0,
            "model": model_path,
            "final_patch": patch,
        }
    ]
    by_tool = observations(history)
    step_index = 0
    for event in history:
        if event.get("kind") != "ActionEvent" or event.get("source") != "agent":
            continue
        step_index += 1
        action = event.get("action")
        tool_call = event.get("tool_call")
        action_payload = action if isinstance(action, dict) and action else tool_call
        if not action_payload:
            action_payload = {"summary": event.get("summary") or ""}
        tool_call_id = str(event.get("tool_call_id") or "")
        action_type = "action"
        if isinstance(action, dict):
            action_type = str(action.get("kind") or event.get("tool_name") or action_type)
        else:
            action_type = str(event.get("tool_name") or action_type)
        records.append(
            {
                "record_type": "step",
                "step_id": str(event.get("id") or f"{trajectory_id}-step-{step_index}"),
                "step_index": step_index,
                "timestamp": str(event.get("timestamp") or started_at),
                "action_type": action_type,
                "action_content": json.dumps(action_payload, ensure_ascii=False),
                "observation": by_tool.get(tool_call_id, ""),
                "raw_llm_output": thought_text(event),
                "pre_action_state_path": None,
                "metadata": {
                    "source": "official_openhands_history",
                    "event_id": event.get("id"),
                    "tool_call_id": tool_call_id or None,
                },
            }
        )
    if step_index == 0:
        raise ValueError(f"source history has no agent ActionEvent: {task_id}")
    records[0]["total_steps"] = step_index
    records.append(
        {
            "record_type": "finish",
            "success": success,
            "total_steps": step_index,
            "finished_at": finished_at,
            "final_patch": patch,
            "error": None,
        }
    )
    return records, trajectory_id


def trajectory_bytes(records: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        for record in records
    )


def memory_payload(
    records: list[dict[str, Any]], trajectory_path: Path, task_id: str
) -> dict[str, Any]:
    meta = records[0]
    steps = [record for record in records if record.get("record_type") == "step"]
    return {
        "trajectory_id": meta["trajectory_id"],
        "task_id": task_id,
        "task_type": "swebench_official_openhands",
        "success": True,
        "key_steps": [
            {
                "step_id": step["step_id"],
                "step_index": step["step_index"],
                "action_type": step["action_type"],
                "action_content": step["action_content"][:200],
                "observation": step["observation"][:200],
            }
            for step in steps
        ],
        "internal_states": {},
        "final_patch": str(meta.get("final_patch") or "")[:3000],
        "task_description": str(meta.get("task_description") or "")[:500],
        "provenance": {
            "schema_version": 1,
            "dataset": "swe_lite",
            "split_role": "train",
            "branch": "resolved_baseline",
            "task_id": task_id,
            "source_trajectory_path": str(trajectory_path),
            "source_trajectory_sha256": sha256_file(trajectory_path),
            "validation_protocol": VALIDATION_PROTOCOL,
            "audit_status": "verified_from_official_eval_binary_status",
        },
        "artifact_schema_version": 2,
    }


def verify_official_gate(official_root: Path) -> dict[str, Any]:
    eval_root = official_root / "evaluation"
    if not (eval_root / "OFFICIAL_COMPLETE").is_file():
        raise ValueError("official evaluation lacks OFFICIAL_COMPLETE")
    summary = json.loads((eval_root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("all_terminal") is not True or summary.get("all_binary") is not True:
        raise ValueError(f"official evaluation is not binary-complete: {summary}")
    models = summary.get("models") or {}
    if len(models) != 2:
        raise ValueError("official evaluation must contain exactly two model denominators")
    for name, counts in models.items():
        if int(counts.get("resolved", 0)) + int(counts.get("unresolved", 0)) != 300:
            raise ValueError(f"official model denominator is not 300 binary rows: {name}")
        if int(counts.get("eval_error", 0)) or int(counts.get("pending", 0)):
            raise ValueError(f"official model has non-binary rows: {name}")
    return summary


def prepare(args: argparse.Namespace) -> int:
    summary = verify_official_gate(args.official_root)
    train_ids = read_ids(args.train_ids, 150)
    test_ids = read_ids(args.test_ids, 150)
    if sha256_file(args.train_ids) != TRAIN_SHA256:
        raise ValueError("frozen Lite train150 SHA-256 mismatch")
    if sha256_file(args.test_ids) != TEST_SHA256:
        raise ValueError("frozen Lite test150 SHA-256 mismatch")
    if set(train_ids) & set(test_ids):
        raise ValueError("frozen Lite train/test overlap is non-zero")

    prediction_root = args.official_root / "predictions" / args.official_model
    predictions_path = prediction_root / "predictions.jsonl"
    provenance_path = prediction_root / "provenance.jsonl"
    predictions = index_unique(read_jsonl(predictions_path), "instance_id", 300)
    provenance = index_unique(read_jsonl(provenance_path), "instance_id", 300)
    tasks = index_unique(json.loads(args.dataset_json.read_text(encoding="utf-8")), "instance_id", 300)
    official_status_root = (
        args.official_root / "evaluation" / "models" / args.official_model / "status"
    )

    root = args.artifact_root
    work = root / "work"
    resolved_dir = work / "resolved_trajectories"
    failed_dir = work / "failed_trajectories"
    for directory in (resolved_dir, failed_dir, root / "memory", root / "skills", work / "rewind"):
        directory.mkdir(parents=True, exist_ok=True)

    resolved: list[str] = []
    unresolved: list[str] = []
    evidence: list[dict[str, Any]] = []
    for task_id in train_ids:
        status_path = official_status_root / f"{task_id}.json"
        if not status_path.is_file():
            raise ValueError(f"missing official status: {status_path}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        state = str(status.get("status") or "")
        if state not in {"resolved", "unresolved"}:
            raise ValueError(f"non-binary official status for {task_id}: {state}")
        prediction = predictions[task_id]
        source_value = str(provenance[task_id].get("source") or "")
        terminal_error_row: Path | None = None
        if source_value == TERMINAL_GENERATION_FAILURE:
            if args.terminal_history_root is None:
                raise ValueError(
                    f"terminal history root is required for {task_id}: {source_value}"
                )
            row, terminal_error_row, archive = archived_terminal_failure_row(
                args.terminal_history_root, task_id
            )
            source = archive
            row_path = archive
            source_kind = "archived_terminal_generation_failure"
        else:
            source = Path(source_value)
            if not source.is_dir():
                raise ValueError(
                    f"missing exact final-prediction history source for {task_id}: {source_value}"
                )
            row, row_path = source_row(
                source, task_id, str(prediction.get("model_patch") or "")
            )
            source_kind = provenance[task_id].get("source_kind")
        records, trajectory_id = make_trajectory(
            model_key=args.model_key,
            model_path=str(args.model_path.resolve()),
            task=tasks[task_id],
            row=row,
            prediction=prediction,
            official_status=status,
            source_path=source,
            source_row_path=row_path,
        )
        target_dir = resolved_dir if state == "resolved" else failed_dir
        trajectory_path = target_dir / f"{task_id}_{trajectory_id[:8]}.jsonl"
        stable_write(trajectory_path, trajectory_bytes(records))
        if state == "resolved":
            resolved.append(task_id)
            memory_path = root / "memory" / f"{trajectory_id}.json"
            stable_json(memory_path, memory_payload(records, trajectory_path, task_id))
        else:
            unresolved.append(task_id)
        evidence_row = {
                "task_id": task_id,
                "split_role": "train",
                "official_status": state,
                "official_status_path": str(status_path),
                "official_status_sha256": sha256_file(status_path),
                "prediction_source_kind": source_kind,
                "prediction_source": str(source),
                "source_row": str(row_path),
                "source_row_sha256": sha256_file(row_path),
                "trajectory": str(trajectory_path),
                "trajectory_sha256": sha256_file(trajectory_path),
            }
        if terminal_error_row is not None:
            evidence_row.update(
                {
                    "terminal_failure_error_row": str(terminal_error_row),
                    "terminal_failure_error_row_sha256": sha256_file(terminal_error_row),
                    "terminal_failure_archive_sha256": sha256_file(source),
                }
            )
        evidence.append(evidence_row)

    stable_json(work / "resolved_tasks.json", resolved)
    stable_json(work / "unresolved_tasks.json", unresolved)
    stable_write(work / "train_ids.txt", args.train_ids.read_bytes())
    stable_write(work / "test_ids.txt", args.test_ids.read_bytes())
    stable_json(work / "source_evidence.json", evidence)
    preparation = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "dataset": "swe_lite",
        "model_key": args.model_key,
        "model_path": str(args.model_path.resolve()),
        "official_model": args.official_model,
        "official_summary_sha256": sha256_file(args.official_root / "evaluation" / "summary.json"),
        "official_all_binary": summary["all_binary"],
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "train_sha256": TRAIN_SHA256,
        "test_sha256": TEST_SHA256,
        "train_test_overlap": 0,
        "resolved": len(resolved),
        "unresolved": len(unresolved),
        "archived_terminal_failure_trajectories": sum(
            row.get("prediction_source_kind")
            == "archived_terminal_generation_failure"
            for row in evidence
        ),
        "source_evidence_sha256": sha256_file(work / "source_evidence.json"),
        "ground_truth_policy": (
            "reference patch remains only in external train metadata and is exposed "
            "only by the guarded locator retry after a valid ordinary failure"
        ),
        "test_trajectory_count": 0,
    }
    stable_json(root / "preparation_manifest.json", preparation)
    if not (root / "frozen_manifest.json").exists():
        atomic_json(
            root / "frozen_manifest.json",
            {
                "schema_version": 2,
                "protocol_id": PROTOCOL_ID,
                "dataset": "swe_lite",
                "model_key": args.model_key,
                "model_path": str(args.model_path.resolve()),
                "status": "training",
                "train_split_sha256": TRAIN_SHA256,
                "test_split_sha256": TEST_SHA256,
                "train_test_overlap": 0,
                "train_count": 150,
                "processed_train_cases": 150,
                "resolved_memory_cases": len(resolved),
                "eligible_failed_trajectories": len(unresolved),
                "ground_truth_locator_retry_only": True,
                "test_trajectory_count": 0,
            },
        )
    print(json.dumps(preparation, indent=2))
    return 0


def latest_results(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for row in read_jsonl(path):
            task_id = str(row.get("task_id") or "")
            if task_id:
                result[task_id] = row
    return result


def result_is_retryable(row: dict[str, Any]) -> bool:
    return bool(
        row.get("ca_analysis_failed")
        or row.get("validation_protocol") != VALIDATION_PROTOCOL
        or row.get("final_failure_reason") == "infrastructure"
        or any(
            value.get("reflection_reason") == "infrastructure"
            for value in row.get("rounds") or []
        )
    )


def training_state(root: Path) -> dict[str, Any]:
    requested = json.loads((root / "work" / "unresolved_tasks.json").read_text())
    latest = latest_results(root / "work" / "results" / "results.jsonl")
    pending: list[str] = []
    retryable_ordinary: list[str] = []
    retryable_ground_truth: list[str] = []
    gt_eligible: list[str] = []
    successful: list[str] = []
    final_failed: list[str] = []
    gt_used: list[str] = []
    for task_id in requested:
        row = latest.get(task_id)
        if row is None:
            pending.append(task_id)
        elif result_is_retryable(row):
            if row.get("ground_truth_assisted") is True:
                retryable_ground_truth.append(task_id)
            else:
                retryable_ordinary.append(task_id)
        elif row.get("final_success") is True:
            successful.append(task_id)
            if row.get("ground_truth_assisted") is True:
                gt_used.append(task_id)
        elif row.get("ground_truth_assisted") is True:
            final_failed.append(task_id)
            gt_used.append(task_id)
        else:
            gt_eligible.append(task_id)
    return {
        "requested": len(requested),
        "recorded": len(latest),
        "pending": pending,
        "retryable_ordinary": retryable_ordinary,
        "retryable_ground_truth": retryable_ground_truth,
        "ground_truth_eligible": gt_eligible,
        "successful": successful,
        "final_failed": final_failed,
        "ground_truth_used": gt_used,
        "complete": not (
            pending or retryable_ordinary or retryable_ground_truth or gt_eligible
        ),
    }


def state(args: argparse.Namespace) -> int:
    payload = training_state(args.artifact_root)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["complete"] else 1


def finalize(args: argparse.Namespace) -> int:
    root = args.artifact_root.resolve()
    state_payload = training_state(root)
    if not state_payload["complete"]:
        raise ValueError("training results are not complete")
    results = root / "work" / "results" / "results.jsonl"
    validator = Path(__file__).resolve().parent / "validate_frozen_skills_artifact.py"
    command = [
        sys.executable,
        str(validator),
        "--root", str(root),
        "--dataset", "swe_lite",
        "--train-ids", str(root / "work" / "train_ids.txt"),
        "--test-ids", str(root / "work" / "test_ids.txt"),
        "--resolved-tasks", str(root / "work" / "resolved_tasks.json"),
        "--unresolved-tasks", str(root / "work" / "unresolved_tasks.json"),
        "--results", str(results),
        "--quarantine-root", str(args.quarantine_root.resolve()),
        "--repair",
    ]
    completed = subprocess.run(command, text=True, check=False)
    if completed.returncode:
        raise ValueError("strict artifact repair/audit failed")
    audit = json.loads((root / "ARTIFACT_AUDIT.json").read_text(encoding="utf-8"))
    if audit.get("valid") is not True:
        raise ValueError("strict artifact audit is invalid")
    analysis_skills = int(audit["counts"]["analysis_skills"])
    feedback_skills = int(audit["counts"]["feedback_summary_skills"])
    if analysis_skills < 3 or feedback_skills != 1:
        raise ValueError(
            f"formal skills gate failed: analysis={analysis_skills} feedback={feedback_skills}"
        )
    preparation = json.loads((root / "preparation_manifest.json").read_text())
    manifest_path = root / "frozen_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": "frozen",
            "official_recovery_successes": len(state_payload["successful"]),
            "feedback_summary_skills": feedback_skills,
            "release_source_trajectories_included": True,
            "recorded_failed_cases": state_payload["requested"],
            "infrastructure_retry_rows": 0,
            "recovered_cases": len(state_payload["successful"]),
            "analysis_skill_count": analysis_skills,
            "feedback_summary_skill_count": feedback_skills,
            "ground_truth_assisted_case_count": len(state_payload["ground_truth_used"]),
            "test_trajectory_count": 0,
            "validation_protocol": VALIDATION_PROTOCOL,
            "registry_access_allowed": False,
            "official_eval_all_binary": True,
            "official_summary_sha256": preparation["official_summary_sha256"],
            "frozen_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    atomic_json(manifest_path, manifest)
    completed = subprocess.run(command[:-1] + ["--update-manifest"], text=True, check=False)
    if completed.returncode:
        raise ValueError("strict frozen-manifest update failed")
    print((root / "manifest_validation.json").read_text(encoding="utf-8"))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--artifact-root", required=True, type=Path)
    prepare_parser.add_argument("--model-key", required=True)
    prepare_parser.add_argument("--model-path", required=True, type=Path)
    prepare_parser.add_argument("--official-model", required=True)
    prepare_parser.add_argument("--train-ids", required=True, type=Path)
    prepare_parser.add_argument("--test-ids", required=True, type=Path)
    prepare_parser.add_argument("--dataset-json", required=True, type=Path)
    prepare_parser.add_argument("--official-root", required=True, type=Path)
    prepare_parser.add_argument("--terminal-history-root", type=Path)
    prepare_parser.set_defaults(func=prepare)

    state_parser = subparsers.add_parser("state")
    state_parser.add_argument("--artifact-root", required=True, type=Path)
    state_parser.set_defaults(func=state)

    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--artifact-root", required=True, type=Path)
    finalize_parser.add_argument("--quarantine-root", required=True, type=Path)
    finalize_parser.set_defaults(func=finalize)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
