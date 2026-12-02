#!/usr/bin/env python3
"""Freeze all IssueLocalization cases from the 30 already-covered repositories."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = Path("/new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw/data")
OLD = PROJECT / "data/splits/hybridgym_issuelocalize_1251/cohort_qwen36_binary_1251.txt"
OUT = PROJECT / "data/splits/hybridgym_issuelocalize_30repos"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> int:
    old_ids = set(OLD.read_text().splitlines())
    frames = [pd.read_parquet(p, columns=["instance_id", "repo"]) for p in sorted(RAW.glob("train-*.parquet"))]
    frame = pd.concat(frames, ignore_index=True)
    repo_by_id = dict(zip(frame.instance_id.astype(str), frame.repo.astype(str)))
    repositories = sorted({repo_by_id[i] for i in old_ids})
    if len(repositories) != 30:
        raise SystemExit(f"expected exactly 30 previously covered repositories, got {len(repositories)}")
    selected = sorted(
        frame.loc[frame.repo.astype(str).isin(repositories), "instance_id"].astype(str).unique()
    )
    selected_set = set(selected)
    overlap = len(selected_set & old_ids)
    payload = "\n".join(selected) + "\n"
    repo_payload = "\n".join(repositories) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repositories_30.txt").write_text(repo_payload)
    (OUT / "all_cases_30repos.txt").write_text(payload)
    counts = Counter(repo_by_id[i] for i in selected)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "selection": "all IssueLocalization cases from the 30 repositories already represented in the Qwen3.6 completed cohort",
        "random": False,
        "repository_count": len(repositories),
        "case_count": len(selected),
        "reused_qwen36_completed_cases": overlap,
        "new_cases_after_three_dataset_gate": len(selected) - overlap,
        "repositories": [{"repo": repo, "cases": counts[repo]} for repo in repositories],
        "files": {
            "repositories": {"path": str(OUT / "repositories_30.txt"), "sha256": sha(repo_payload)},
            "cases": {"path": str(OUT / "all_cases_30repos.txt"), "sha256": sha(payload)},
        },
        "start_gate": "verified_lite_gaia_all_models_methods_complete",
        "reporting": ["micro success", "repository-macro success", "repository-cluster bootstrap 95% CI"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
