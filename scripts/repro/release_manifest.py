#!/usr/bin/env python3
"""Create/verify a deterministic manifest of release-critical files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from paths import REPO_ROOT


OUTPUT = REPO_ROOT / "RELEASE_MANIFEST.json"
ROOTS = (
    ".github", "mica", "configs", "scripts/repro", "data/splits/gaia_protocol_20260826",
    "data/splits/skills_train_mini50_protocol_20260824", "docs/mi_doc_library",
    "knowledge_base", "docker", "integrations", "third_party", "tests", "results",
)
EXCLUDED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
EXCLUDED_NAMES = {
    "index.faiss",
    "index_ids.json",
    "current_snapshot_20260820.json",
    "current_snapshot_20260823.json",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory() -> list[dict[str, object]]:
    files = [REPO_ROOT / name for name in (
        "pyproject.toml", "uv.lock", "README.md", "LICENSE", "CITATION.cff",
        "THIRD_PARTY.md", "CONTRIBUTING.md", "SECURITY.md", ".env.example",
        ".gitignore", ".gitattributes", ".dockerignore", "Makefile",
        "docs/REPRODUCIBILITY.md",
        "docs/PAPER_CHAPTER_3_METHODS.md",
        "docs/FORMAL_METHOD_RELEASE_INTEGRITY.md",
        "docs/EXPERIMENT_RUNBOOK_AND_FAILURE_LEDGER.md",
        "docs/traied_skills_8.23.md",
        "experiments/final_3layer/README.md",
        "data/README.md", "data/skills_frozen/FORMAL_ARTIFACTS.md",
        "scripts/CURRENT_FORMAL_ENTRYPOINTS.md",
        "scripts/run_ca_rewind_loop.py",
        "scripts/run_direct_llm_localization.py",
        "scripts/run_formal_mica_online_swe_20260826.py",
        "scripts/run_meta_harness_generator.py",
        "scripts/calibrate_l2_entropy_threshold.py",
        "scripts/collect_papers.py",
        "scripts/extract_l2_entropy_calibration_observations.py",
        "scripts/faiss_flat_ip_sidecar.py",
        "scripts/preflight_formal_experiment_20260821.py",
        "scripts/report_frozen_skills_artifact.py",
        "scripts/validate_frozen_skills_artifact.py",
        "scripts/validate_train_test_isolation.py",
    )]
    for root in ROOTS:
        files.extend(
            path for path in (REPO_ROOT / root).rglob("*")
            if path.is_file()
            and not EXCLUDED_PARTS.intersection(path.relative_to(REPO_ROOT).parts)
            and path.name != ".DS_Store"
            and path.name not in EXCLUDED_NAMES
        )
    return [
        {"path": str(path.relative_to(REPO_ROOT)), "bytes": path.stat().st_size, "sha256": digest(path)}
        for path in sorted(set(files))
        if path != OUTPUT
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    current = {"schema_version": 1, "files": inventory()}
    if args.write:
        OUTPUT.write_text(json.dumps(current, indent=2) + "\n")
        print(OUTPUT)
        return 0
    expected = json.loads(OUTPUT.read_text())
    if expected != current:
        print("release manifest mismatch")
        return 1
    print("release manifest ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
