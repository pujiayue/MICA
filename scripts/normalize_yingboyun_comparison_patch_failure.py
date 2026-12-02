#!/usr/bin/env python3
"""Audit and normalize one user-approved deterministic patch-apply failure."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any


def atomic_json(path: Path, value: dict[str, Any]) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--authority", required=True)
    args = parser.parse_args()

    model_root = args.evaluation_root / "models" / args.model
    status_path = model_root / "status" / f"{args.instance_id}.json"
    status = json.loads(status_path.read_text())
    if status.get("status") == "unresolved" and status.get(
        "official_classification"
    ) == "patch_apply_failed_user_normalized_unresolved":
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    if status.get("status") != "eval_error" or status.get("returncode") != 21:
        raise ValueError(f"unexpected source status: {status}")
    if int(status.get("attempts") or 0) < 3:
        raise ValueError("normalization requires three completed attempts")

    prediction = read_prediction(args.predictions, args.instance_id)
    prediction_digest = hashlib.sha256(
        json.dumps(prediction, sort_keys=True).encode()
    ).hexdigest()
    if prediction_digest != status.get("prediction_sha256"):
        raise ValueError("prediction digest differs from evaluated status")
    patch = str(prediction.get("model_patch") or "")
    if not patch.strip():
        raise ValueError("expected a non-empty deterministic invalid patch")

    case_root = model_root / "cases" / args.instance_id.replace("__", "--")
    attempts = sorted((case_root / "buildkit_attempts").glob("*"))
    if len(attempts) < 3:
        raise ValueError(f"expected at least three BuildKit attempts, got {len(attempts)}")
    evidence = []
    for attempt in attempts:
        applied_path = attempt / "artifacts" / "patch_applied"
        output_path = attempt / "artifacts" / "test_output.txt"
        if applied_path.read_text().strip() != "0":
            raise ValueError(f"attempt unexpectedly applied the patch: {attempt}")
        if ">>>>> Patch Apply Failed" not in output_path.read_text(errors="replace"):
            raise ValueError(f"missing official patch failure marker: {attempt}")
        evidence.append(
            {
                "attempt": str(attempt),
                "patch_applied": False,
                "test_output": str(output_path),
            }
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
    decision = {
        "schema_version": 1,
        "instance_id": args.instance_id,
        "model_name_or_path": args.model,
        "source_status": "eval_error",
        "normalized_status": "unresolved",
        "official_classification": "patch_apply_failed_user_normalized_unresolved",
        "authority": args.authority,
        "prediction_sha256": prediction_digest,
        "patch_chars": len(patch),
        "patch_diff_headers": patch.count("\ndiff --git ")
        + int(patch.startswith("diff --git ")),
        "attempts": evidence,
        "original_status": str(archived_status),
        "normalized_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": (
            "The submitted method patch deterministically failed to apply. "
            "The user explicitly requested counting this method-level failure "
            "as unresolved while retaining the original evaluator evidence."
        ),
    }
    atomic_json(archive_root / "decision.json", decision)
    normalized = {
        **status,
        "status": "unresolved",
        "resolved": False,
        "official_classification": decision["official_classification"],
        "normalization_authority": args.authority,
        "normalization_decision": str(archive_root / "decision.json"),
        "original_status": str(archived_status),
        "normalized_at": decision["normalized_at"],
    }
    atomic_json(status_path, normalized)
    print(json.dumps(normalized, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
