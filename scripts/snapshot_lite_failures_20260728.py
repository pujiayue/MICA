#!/usr/bin/env python3
"""Keep a compact, append-only ledger of Lite first-pass failures."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def rows(path: Path):
    with path.open(encoding="utf-8", errors="replace") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield line_number, row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    args = parser.parse_args()

    known: set[tuple[str, str, int]] = set()
    existing: list[dict] = []
    if args.ledger.exists():
        for _, row in rows(args.ledger):
            key = (
                str(row.get("source", "")),
                str(row.get("instance_id", "")),
                int(row.get("source_line", 0)),
            )
            known.add(key)
            existing.append(row)

    additions: list[dict] = []
    for source in sorted(args.output_root.rglob("output_errors.jsonl")):
        for line_number, row in rows(source):
            instance_id = str(row.get("instance_id") or row.get("id") or "")
            key = (str(source), instance_id, line_number)
            if not instance_id or key in known:
                continue
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            additions.append(
                {
                    "recorded_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                    "worker": args.worker,
                    "instance_id": instance_id,
                    "error": str(row.get("error") or "")[:8000],
                    "max_iterations": metadata.get("max_iterations"),
                    "source": str(source),
                    "source_line": line_number,
                }
            )
            known.add(key)

    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a", encoding="utf-8") as target:
        for row in additions:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"worker={args.worker} added={len(additions)} existing={len(existing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
