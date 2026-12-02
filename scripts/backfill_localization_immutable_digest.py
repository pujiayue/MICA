#!/usr/bin/env python3
"""Backfill auditable localization digests from immutable L1 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def stable_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--localizations", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--orphan-archive", type=Path, required=True)
    args = parser.parse_args()

    lines = args.results.read_text(encoding="utf-8", errors="strict").splitlines()
    rows: list[dict] = []
    changed = 0
    verified = 0
    for line_number, line in enumerate(lines, start=1):
        row = json.loads(line)
        localization = row.get("localization_result")
        if not localization:
            rows.append(row)
            continue
        if not isinstance(localization, dict):
            raise TypeError(f"line {line_number}: localization_result is not an object")
        task_id = str(row.get("task_id") or "")
        if not task_id:
            raise ValueError(f"line {line_number}: missing task_id")
        artifact_path = args.localizations / f"{task_id}.json"
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        if artifact != localization:
            raise RuntimeError(
                f"line {line_number}: result localization differs from immutable "
                f"artifact {artifact_path}"
            )
        digest = stable_digest(artifact)
        existing = str(row.get("localization_immutable_digest") or "")
        if existing and existing != digest:
            raise RuntimeError(
                f"line {line_number}: existing digest conflicts with {artifact_path}"
            )
        if not existing:
            row["localization_immutable_digest"] = digest
            changed += 1
        verified += 1
        rows.append(row)

    args.backup.parent.mkdir(parents=True, exist_ok=True)
    if args.backup.exists():
        raise FileExistsError(f"backup already exists: {args.backup}")
    shutil.copy2(args.results, args.backup)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{args.results.name}.", suffix=".tmp", dir=args.results.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, args.results)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    task_ids = {str(row.get("task_id") or "") for row in rows}
    orphaned = 0
    for artifact_path in sorted(args.localizations.glob("*.json")):
        if artifact_path.stem in task_ids:
            continue
        args.orphan_archive.mkdir(parents=True, exist_ok=True)
        destination = args.orphan_archive / artifact_path.name
        if destination.exists():
            raise FileExistsError(f"orphan archive target exists: {destination}")
        shutil.move(str(artifact_path), str(destination))
        orphaned += 1

    print(
        json.dumps(
            {
                "results": str(args.results),
                "rows": len(rows),
                "localizations_verified": verified,
                "digests_added": changed,
                "backup": str(args.backup),
                "orphan_localizations_quarantined": orphaned,
                "orphan_archive": str(args.orphan_archive),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
