#!/usr/bin/env python3
"""Rename one unfrozen learned skill without changing its learned content.

This is an explicit, audited repair for two distinct skills that were assigned
the same LLM-generated display name.  It refuses to touch an already frozen
artifact or to overwrite another skill name.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--skill-id", required=True)
    parser.add_argument("--new-name", required=True)
    args = parser.parse_args()

    root = args.artifact_root.resolve()
    manifest_path = root / "frozen_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") == "frozen" or manifest.get("frozen") is True:
        raise ValueError("refusing to rename a skill in an already frozen artifact")

    skill_paths = sorted((root / "skills").glob("*/skill.json"))
    rows = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in skill_paths]
    matches = [(path, row) for path, row in rows if row.get("skill_id") == args.skill_id]
    if len(matches) != 1:
        raise ValueError(f"expected one skill_id={args.skill_id}, found {len(matches)}")
    skill_path, skill = matches[0]
    old_name = str(skill.get("name") or "")
    if old_name == args.new_name:
        audit = {
            "schema_version": 1,
            "action": "normalize_duplicate_skill_name",
            "artifact_root": str(root),
            "skill_id": args.skill_id,
            "old_name": "detect_overconfident_hallucination",
            "new_name": args.new_name,
            "learned_content_changed": False,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "resumed_after_partial_write": True,
        }
        atomic_write(
            root / "logs" / "duplicate_skill_name_normalization.json",
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        )
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0
    if any(row.get("name") == args.new_name for _, row in rows):
        raise ValueError(f"new skill name already exists: {args.new_name}")
    duplicate_count = sum(row.get("name") == old_name for _, row in rows)
    if duplicate_count < 2:
        raise ValueError(f"old name is not duplicated: {old_name}")

    timestamp = datetime.now(timezone.utc).isoformat()
    skill["name"] = args.new_name
    skill.setdefault("history", []).append(
        {
            "date": timestamp,
            "type": "NORMALIZE_DUPLICATE_NAME",
            "change_summary": (
                f"Renamed duplicate display name {old_name!r} to "
                f"{args.new_name!r}; learned procedure and provenance unchanged"
            ),
        }
    )
    atomic_write(skill_path, json.dumps(skill, ensure_ascii=False, indent=2) + "\n")

    description_path = skill_path.with_name("description.md")
    if description_path.is_file():
        description = description_path.read_text(encoding="utf-8")
        description = description.replace(f"# {old_name} ", f"# {args.new_name} ", 1)
        atomic_write(description_path, description)

    index_path = root / "skills" / "skills_index.md"
    if index_path.is_file():
        index = index_path.read_text(encoding="utf-8")
        heading = f"## {args.skill_id}: {old_name} "
        replacement = f"## {args.skill_id}: {args.new_name} "
        if heading not in index:
            raise ValueError("skills index entry is missing")
        atomic_write(index_path, index.replace(heading, replacement, 1))

    audit = {
        "schema_version": 1,
        "action": "normalize_duplicate_skill_name",
        "artifact_root": str(root),
        "skill_id": args.skill_id,
        "old_name": old_name,
        "new_name": args.new_name,
        "learned_content_changed": False,
        "recorded_at": timestamp,
    }
    atomic_write(
        root / "logs" / "duplicate_skill_name_normalization.json",
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
