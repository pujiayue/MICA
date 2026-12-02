#!/usr/bin/env python3
"""Prepare Qwen3.5 baseline ledgers for strict binary official completion.

The operation is recoverable: non-binary status directories and stale
one-pass markers are moved to timestamped audit archives, never deleted.
Generation outputs remain in place so the official evaluator can immediately
consume every already-generated case; only cases without output are retried.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def generated_ids(root: Path) -> set[str]:
    found: set[str] = set()
    for output in root.rglob("output.jsonl"):
        for line in output.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            value = row.get("instance_id") or row.get("id") or row.get("task_id")
            if value:
                found.add(str(value))
    return found


def archive_nonbinary(eval_root: Path, archive: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not eval_root.is_dir():
        return counts
    for status_file in sorted(eval_root.glob("*/status.json")):
        row = read_json(status_file)
        status = str(row.get("status") or "missing")
        counts[status] += 1
        policy = str(row.get("resolution_policy") or "")
        is_official_swe = (
            status in {"resolved", "unresolved"}
            and policy == "official_swebench_evaluation"
        )
        if is_official_swe:
            continue
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / status_file.parent.name
        if target.exists():
            target = archive / f"{status_file.parent.name}.{status}"
        shutil.move(str(status_file.parent), str(target))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"),
    )
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    archive_root = args.root / "audit" / f"strict_binary_repair_{stamp}"
    archive_root.mkdir(parents=True, exist_ok=True)

    eval_audit: dict[str, Any] = {}
    for short in ("lite", "verified"):
        counts = archive_nonbinary(
            args.root / "eval" / f"{short}_official",
            archive_root / "nonbinary_status" / short,
        )
        eval_audit[short] = dict(counts)

    marker_archive = archive_root / "stale_worker_markers"
    for marker in sorted((args.root / "records" / "workers").glob("*.one_pass_complete")):
        marker_archive.mkdir(parents=True, exist_ok=True)
        shutil.move(str(marker), str(marker_archive / marker.name))

    generation = {
        short: len(generated_ids(args.root / "outputs" / dirname))
        for short, dirname in {
            "lite": "lite",
            "verified": "verified",
            "gaia": "gaia",
            "hybridgym_1251": "hybridgym_issuelocalize",
        }.items()
    }
    audit = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy": "strict resolved/unresolved only; no assumed verdicts",
        "archived_pre_repair_status_counts": eval_audit,
        "generated_unique_ids_before_repair": generation,
        "archive_root": str(archive_root),
    }
    (archive_root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
