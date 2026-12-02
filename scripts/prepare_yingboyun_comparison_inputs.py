#!/usr/bin/env python3
"""Freeze model-specific Lite comparison inputs from official baseline evidence."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import manage_yingboyun_lite_skills_training as common
import run_yingboyun_lite_offline_diagnostics as diagnostics


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(errors="replace").splitlines() if line.strip()]


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_trajectory(path: Path, meta, steps, final_patch: str) -> None:
    meta.success = False
    meta.total_steps = len(steps)
    meta.final_patch = final_patch
    rows = [{"record_type": "meta", **dataclasses.asdict(meta)}]
    rows.extend({"record_type": "step", **dataclasses.asdict(step)} for step in steps)
    rows.append(
        {
            "record_type": "finish",
            "success": False,
            "total_steps": len(steps),
            "finished_at": meta.finished_at,
            "final_patch": final_patch,
            "error": "official_baseline_unresolved",
        }
    )
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def feedback_text(method: str, diagnosis: dict) -> str:
    label = "AgentTracer-v2" if method == "agenttracer_v2" else "LLM-as-judge"
    return (
        f"[{label} feedback]\n"
        f"Rewind target: step {int(diagnosis['error_step_index'])}\n"
        f"Diagnosis: {str(diagnosis['reason']).strip()}\n"
        f"Corrective guidance: {str(diagnosis['recommendation']).strip()}\n\n"
        "Continue from before the identified step. Re-check the repository evidence "
        "and failing tests before editing, and do not repeat the diagnosed action."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--official-model", required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--test-ids", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    train_ids = common.read_ids(args.train_ids, 150)
    test_ids = common.read_ids(args.test_ids, 150)
    if set(train_ids) & set(test_ids):
        raise ValueError("frozen train/test overlap")
    predictions_path = args.official_root / "predictions" / args.official_model / "predictions.jsonl"
    provenance_path = args.official_root / "predictions" / args.official_model / "provenance.jsonl"
    predictions = common.index_unique(read_jsonl(predictions_path), "instance_id", 300)
    provenance = common.index_unique(read_jsonl(provenance_path), "instance_id", 300)
    tasks = common.index_unique(json.loads(args.dataset_json.read_text()), "instance_id", 300)
    status_root = args.official_root / "evaluation" / "models" / args.official_model / "status"

    statuses: dict[str, str] = {}
    for task_id in train_ids + test_ids:
        status_path = status_root / f"{task_id}.json"
        if not status_path.is_file():
            raise ValueError(f"missing official status: {task_id}")
        statuses[task_id] = str(json.loads(status_path.read_text()).get("status") or "")

    train_unresolved = [task_id for task_id in train_ids if statuses[task_id] == "unresolved"]
    test_unresolved_official = [
        task_id for task_id in test_ids if statuses[task_id] == "unresolved"
    ]
    test_nonbinary = [task_id for task_id in test_ids if statuses[task_id] not in {"resolved", "unresolved"}]

    frozen = args.output_root / "frozen"
    trajectory_root = frozen / "trajectories"
    train_trajectory_root = frozen / "train_trajectories"
    diagnosis_root = frozen / "diagnoses"
    for path in (trajectory_root, train_trajectory_root, diagnosis_root):
        path.mkdir(parents=True, exist_ok=True)

    atomic_json(frozen / "test_unresolved_official.json", test_unresolved_official)
    atomic_text(
        frozen / "test_unresolved_official.txt",
        "\n".join(test_unresolved_official) + "\n",
    )
    atomic_json(frozen / "train_unresolved.json", train_unresolved)
    atomic_text(frozen / "train_unresolved.txt", "\n".join(train_unresolved) + "\n")
    atomic_text(frozen / "test150.txt", args.test_ids.read_text())
    atomic_text(frozen / "train150.txt", args.train_ids.read_text())

    trajectory_ids: dict[str, str] = {}
    evidence: list[dict] = []
    training_input_exclusions: list[dict] = []
    test_input_exclusions: list[dict] = []
    for split, ids, output in (
        ("test", test_unresolved_official, trajectory_root),
        ("train", train_unresolved, train_trajectory_root),
    ):
        for task_id in ids:
            prediction = predictions[task_id]
            source = Path(str(provenance[task_id].get("source") or ""))
            try:
                row, source_row = common.source_row(
                    source, task_id, str(prediction.get("model_patch") or "")
                )
            except ValueError as exc:
                exclusion = {
                    "task_id": task_id,
                    "official_status": statuses[task_id],
                    "source": str(source),
                    "reason": str(exc),
                }
                if split == "train":
                    training_input_exclusions.append(exclusion)
                else:
                    # Error-step localization and rewind require at least one
                    # recorded Act action. Preserve terminal baseline failures
                    # in an explicit audit list instead of fabricating a trace.
                    test_input_exclusions.append(exclusion)
                continue
            meta, steps = diagnostics.build_trajectory(
                tasks[task_id], row, args.model_path, source, source_row
            )
            target = output / f"{task_id}.jsonl"
            write_trajectory(target, meta, steps, str(prediction.get("model_patch") or ""))
            if split == "test":
                trajectory_ids[task_id] = meta.trajectory_id
            evidence.append(
                {
                    "task_id": task_id,
                    "split": split,
                    "official_status": statuses[task_id],
                    "trajectory_id": meta.trajectory_id,
                    "trajectory": str(target),
                    "trajectory_sha256": sha256(target),
                    "source": str(source),
                    "source_row": str(source_row),
                    "source_row_sha256": common.sha256_file(source_row),
                }
            )

    usable_train_unresolved = [
        task_id for task_id in train_unresolved
        if (train_trajectory_root / f"{task_id}.jsonl").is_file()
    ]
    atomic_json(frozen / "train_unresolved.json", usable_train_unresolved)
    atomic_text(
        frozen / "train_unresolved.txt",
        "\n".join(usable_train_unresolved) + "\n",
    )
    usable_test_unresolved = [
        task_id for task_id in test_unresolved_official
        if (trajectory_root / f"{task_id}.jsonl").is_file()
    ]
    atomic_json(frozen / "test_unresolved.json", usable_test_unresolved)
    atomic_text(
        frozen / "test_unresolved.txt",
        "\n".join(usable_test_unresolved) + "\n",
    )

    for method in ("agenttracer_v2", "llm_as_judge"):
        rows: list[dict] = []
        for task_id in usable_test_unresolved:
            source = args.diagnostics_root / args.model_key / method / "cases" / f"{task_id}.json"
            value = json.loads(source.read_text())
            if value.get("status") != "complete":
                raise ValueError(f"incomplete frozen diagnosis: {source}")
            if value.get("trajectory_id") != trajectory_ids[task_id]:
                raise ValueError(f"diagnosis trajectory mismatch: {task_id}")
            diagnosis = value["diagnosis"]
            feedback = feedback_text(method, diagnosis)
            rows.append(
                {
                    "task_id": task_id,
                    "trajectory_id": trajectory_ids[task_id],
                    "feedback_method": method,
                    "feedback_model": diagnosis.get("model") or args.model_path,
                    "error_step_id": diagnosis["error_step_id"],
                    "error_step_index": int(diagnosis["error_step_index"]),
                    "locate_reason": str(diagnosis["reason"]),
                    "error_type": "other",
                    "rounds": [
                        {
                            "round_num": 1,
                            "error_step_id": diagnosis["error_step_id"],
                            "ca_feedback": feedback,
                            "new_trajectory_path": "(diagnosis-only)",
                        }
                    ],
                    "diagnostic_only": True,
                    "feedback_applied": False,
                    "reference_patch_supplied": False,
                    "source": str(source),
                    "source_sha256": sha256(source),
                }
            )
        target = diagnosis_root / f"{method}.jsonl"
        atomic_text(target, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "SWE-bench_Lite",
        "frozen_split": "test150",
        "model_key": args.model_key,
        "model_path": args.model_path,
        "official_model": args.official_model,
        "train150_sha256": sha256(args.train_ids),
        "test150_sha256": sha256(args.test_ids),
        "train_test_overlap": 0,
        "train_unresolved_official": len(train_unresolved),
        "train_unresolved_with_trajectory": len(usable_train_unresolved),
        "training_input_exclusions": training_input_exclusions,
        "test_unresolved_official": len(test_unresolved_official),
        "test_unresolved_with_trajectory": len(usable_test_unresolved),
        "test_input_exclusions": test_input_exclusions,
        # Backward-compatible runnable-subset count used by existing launchers.
        "test_unresolved": len(usable_test_unresolved),
        "test_nonbinary": test_nonbinary,
        "test_unresolved_sha256": sha256(frozen / "test_unresolved.txt"),
        "max_recovery_rounds": 3,
        "act_max_iterations": 500,
        "act_temperature": 1.0,
        "act_top_p": 0.95,
        "feedback_temperature": 0.0,
        "diagnoses_reused_without_regeneration": True,
        "reference_patch_supplied": False,
        "evidence": evidence,
    }
    atomic_json(frozen / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "evidence"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
