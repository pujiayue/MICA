#!/usr/bin/env python3
"""Freeze an auditable inventory for user-authorized train-only MI/skill reuse."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skills-dir", type=Path, required=True)
    parser.add_argument("--mi-docs-dir", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--reuse-reason",
        default=(
            "The user explicitly authorized reusing the original frozen MI library "
            "and train-derived skills for the new L2 run on 2026-09-14."
        ),
        help="Auditable user-authorization note stored in the frozen manifest.",
    )
    args = parser.parse_args()
    skill_files = sorted(args.skills_dir.glob("skill_*/skill.json"))
    mi_files = sorted(args.mi_docs_dir.rglob("*.md"))
    if not skill_files or not mi_files:
        raise SystemExit("skills or MI docs are absent")
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    resolved_sources = int(source.get("official_resolved_source_count") or 0)
    if resolved_sources < 1 or source.get("frozen") is not True:
        raise SystemExit("source manifest is not a frozen externally validated train artifact")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = args.output_dir / "reused_mi_skills_inventory.json"
    manifest_path = args.output_dir / "reused_mi_skills_manifest.json"
    inventory = {
        "schema_version": 1,
        "skills": [
            {"path": str(path.resolve()), "sha256": digest(path)}
            for path in skill_files
        ],
        "mi_docs": [
            {"path": str(path.resolve()), "sha256": digest(path)}
            for path in mi_files
        ],
        "source_manifest": {
            "path": str(args.source_manifest.resolve()),
            "sha256": digest(args.source_manifest),
        },
    }
    rendered = json.dumps(inventory, indent=2, sort_keys=True) + "\n"
    if inventory_path.exists() and inventory_path.read_text() != rendered:
        raise SystemExit(
            f"existing frozen MI/skills inventory differs: {inventory_path}"
        )
    if not inventory_path.exists():
        inventory_path.write_text(rendered)
        os.chmod(inventory_path, 0o444)
    manifest = {
        "schema_version": 1,
        "knowledge_id": "K_train_reused_user_authorized",
        "source_method": "formal_skills_training",
        "reuse_authorized": True,
        "reuse_reason": args.reuse_reason,
        "frozen": True,
        "split_role": "train",
        "official_resolved_source_count": resolved_sources,
        "experience_count": len(skill_files),
        "test_trajectory_count": 0,
        "library_sha256": digest(inventory_path),
        "skill_count": len(skill_files),
        "mi_doc_count": len(mi_files),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    manifest_rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if manifest_path.exists() and manifest_path.read_text() != manifest_rendered:
        # created_at is non-semantic: accept the old manifest only if every
        # frozen content/provenance field is identical.
        old = json.loads(manifest_path.read_text())
        comparable = {key: value for key, value in manifest.items() if key != "created_at"}
        old_comparable = {key: value for key, value in old.items() if key != "created_at"}
        if comparable != old_comparable:
            raise SystemExit(
                f"existing frozen MI/skills manifest differs: {manifest_path}"
            )
    elif not manifest_path.exists():
        manifest_path.write_text(manifest_rendered)
        os.chmod(manifest_path, 0o444)
    print(inventory_path)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
