#!/usr/bin/env python3
"""Reclassify completed SWE generation rows with no patch as retryable.

The ledger is backed up before replacement.  Non-empty and infrastructure
rows remain byte-for-byte equivalent after JSON decoding.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%S%z")
    total = 0
    for path in args.results:
        if not path.is_file():
            raise SystemExit(f"missing result ledger: {path}")
        rows = []
        changed = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("generation_complete") is True
                and not str(row.get("final_patch") or "").strip()
            ):
                row["generation_complete"] = False
                row["final_failure_reason"] = "empty_patch_retry_required"
                row["empty_patch_retry_gate"] = {
                    "schema_version": 1,
                    "reason": "semantic SWE result has no repository diff",
                    "marked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                changed += 1
            rows.append(row)
        backup = path.with_name(f"{path.name}.pre-empty-retry.{stamp}.bak")
        shutil.copy2(path, backup)
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        os.replace(temporary, path)
        total += changed
        print(json.dumps({
            "path": str(path), "backup": str(backup), "changed": changed,
        }))
    print(json.dumps({"total_changed": total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
