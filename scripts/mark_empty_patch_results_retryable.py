#!/usr/bin/env python3
"""Mark semantic result rows with no replay patch as explicitly retryable."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path


PROJECT = Path("/root/MICA/code_ready")


def trajectory_patch(path: Path) -> str:
    patch = ""
    if not path.is_file():
        return patch
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if row.get("record_type") == "finish":
            patch = str(row.get("final_patch") or "")
    return patch


def has_patch(row: dict) -> bool:
    for round_row in reversed(row.get("rounds") or []):
        raw = str(round_row.get("new_trajectory_path") or "")
        if not raw or raw == "(dry-run)":
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = PROJECT / path
        if trajectory_patch(path).strip():
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    summary: dict[str, int] = {}

    for path in args.results:
        if not path.is_file():
            summary[str(path)] = 0
            continue
        lock_path = path.with_name(f".{path.name}.lock")
        with lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            rows = []
            changed = 0
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                reason = str(row.get("final_failure_reason") or "").lower()
                semantic = not row.get("ca_analysis_failed") and reason != "infrastructure"
                if semantic and not has_patch(row):
                    if reason != "empty_patch_retry_required":
                        row["empty_patch_original_failure_reason"] = (
                            row.get("final_failure_reason")
                        )
                        row["final_failure_reason"] = "empty_patch_retry_required"
                        row["empty_patch_retry_gate"] = {
                            "schema_version": 1,
                            "reason": "no_nonempty_patch_in_any_replay_round",
                            "marked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        }
                        changed += 1
                rows.append(row)

            if changed:
                stamp = time.strftime("%Y%m%dT%H%M%S")
                backup = path.with_name(f"{path.name}.pre_empty_gate_{stamp}")
                shutil.copy2(path, backup)
                temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
                temporary.write_text(
                    "".join(
                        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                    ),
                    encoding="utf-8",
                )
                temporary.replace(path)
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        summary[str(path)] = changed

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
