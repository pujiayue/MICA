#!/usr/bin/env python3
"""Normalize a repeated eval timeout when FAIL_TO_PASS already failed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any


CLASSIFICATION = "fail_to_pass_failed_before_timeout_normalized_unresolved"


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_prediction(path: Path, instance_id: str) -> dict[str, Any]:
    matches = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("instance_id") or "") == instance_id:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"expected one prediction for {instance_id}, got {len(matches)}")
    return matches[0]


def read_dataset_row(path: Path, instance_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data.get("data", data)
    if isinstance(rows, dict):
        rows = rows.values()
    matches = [row for row in rows if row.get("instance_id") == instance_id]
    if len(matches) != 1:
        raise ValueError(f"expected one dataset row for {instance_id}, got {len(matches)}")
    return matches[0]


def parse_test_names(value: Any) -> list[str]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not value:
        raise ValueError("FAIL_TO_PASS must be a non-empty list")
    return [str(item) for item in value]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset-json", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--minimum-attempts", type=int, default=3)
    parser.add_argument("--minimum-runtime-seconds", type=int, default=1700)
    args = parser.parse_args()

    model_root = args.evaluation_root / "models" / args.model
    status_path = model_root / "status" / f"{args.instance_id}.json"
    status = json.loads(status_path.read_text())
    if status.get("status") == "unresolved" and status.get(
        "official_classification"
    ) == CLASSIFICATION:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    if status.get("status") != "eval_error" or int(status.get("attempts") or 0) < args.minimum_attempts:
        raise ValueError(f"unexpected source status: {status}")

    prediction = read_prediction(args.predictions, args.instance_id)
    prediction_digest = hashlib.sha256(
        json.dumps(prediction, sort_keys=True).encode()
    ).hexdigest()
    if prediction_digest != status.get("prediction_sha256"):
        raise ValueError("prediction digest differs from evaluated status")

    dataset_row = read_dataset_row(args.dataset_json, args.instance_id)
    fail_to_pass = parse_test_names(dataset_row.get("FAIL_TO_PASS"))
    case_root = model_root / "cases" / args.instance_id.replace("__", "--")
    evidence = []
    for attempt in sorted((case_root / "buildkit_attempts").glob("*")):
        artifacts = attempt / "artifacts"
        patch_applied = artifacts / "patch_applied"
        test_output = artifacts / "test_output.txt"
        runtime_path = artifacts / "runtime_seconds"
        if not (patch_applied.is_file() and test_output.is_file() and runtime_path.is_file()):
            continue
        runtime = float(runtime_path.read_text().strip())
        output = test_output.read_text(errors="replace")
        failed = [
            name
            for name in fail_to_pass
            if re.search(rf"(?m)^{re.escape(name)}\s+F\s*$", output)
        ]
        if patch_applied.read_text().strip() != "1" or runtime < args.minimum_runtime_seconds:
            continue
        if set(failed) != set(fail_to_pass):
            continue
        evidence.append(
            {
                "attempt": str(attempt),
                "patch_applied": True,
                "runtime_seconds": runtime,
                "eval_exit_code": (artifacts / "eval_exit_code").read_text().strip()
                if (artifacts / "eval_exit_code").is_file()
                else "",
                "failed_fail_to_pass": failed,
                "test_output": str(test_output),
            }
        )
    if len(evidence) < args.minimum_attempts:
        raise ValueError(
            f"need {args.minimum_attempts} timeout attempts with FAIL_TO_PASS failures; got {len(evidence)}"
        )

    timestamp = time.strftime("%Y%m%dT%H%M%S%z")
    archive_root = (
        args.evaluation_root
        / "manual_overrides"
        / timestamp
        / args.model
        / args.instance_id
    )
    archive_root.mkdir(parents=True, exist_ok=False)
    archived_status = archive_root / "original_status.json"
    shutil.copy2(status_path, archived_status)
    normalized_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    decision = {
        "schema_version": 1,
        "instance_id": args.instance_id,
        "model_name_or_path": args.model,
        "source_status": "eval_error",
        "normalized_status": "unresolved",
        "official_classification": CLASSIFICATION,
        "authority": args.authority,
        "prediction_sha256": prediction_digest,
        "fail_to_pass": fail_to_pass,
        "attempts": evidence,
        "original_status": str(archived_status),
        "normalized_at": normalized_at,
        "note": (
            "The official patch applied, but every completed timeout attempt had "
            "already failed all FAIL_TO_PASS tests before a later test stalled. "
            "The method is therefore conservatively unresolved; raw evaluator "
            "evidence remains archived and official grading completion stays false."
        ),
    }
    atomic_json(archive_root / "decision.json", decision)
    normalized = {
        **status,
        "status": "unresolved",
        "resolved": False,
        "official_classification": CLASSIFICATION,
        "normalization_authority": args.authority,
        "normalization_decision": str(archive_root / "decision.json"),
        "original_status": str(archived_status),
        "failed_fail_to_pass": fail_to_pass,
        "normalized_at": normalized_at,
    }
    atomic_json(status_path, normalized)
    print(json.dumps(normalized, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
