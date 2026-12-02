#!/usr/bin/env python3
"""Freeze the full-test, fresh-generation method protocol."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
QUEUE = Path("/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801")
OUT = PROJECT / "data/splits/fullset_method_protocol_20260810"


def read_task_ids(path: Path) -> list[str]:
    rows = json.loads(path.read_text())
    return sorted(str(row["instance_id"]) for row in rows)


def freeze(name: str, ids: list[str]) -> dict:
    payload = "\n".join(ids) + "\n"
    path = OUT / f"{name}.txt"
    path.write_text(payload)
    return {"cases": len(ids), "path": str(path), "sha256": hashlib.sha256(payload.encode()).hexdigest()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {
        "swe_verified": freeze("swe_verified_full500", read_task_ids(PROJECT / "data/swebench_verified_tasks.json")),
        "swe_lite": freeze("swe_lite_full300", read_task_ids(PROJECT / "data/swebench_lite_tasks.json")),
        "gaia_validation": freeze(
            "gaia_validation_full165",
            sorted(line.strip() for line in (QUEUE / "shards/qwen36_core/gaia.all.txt").read_text().splitlines() if line.strip()),
        ),
        "hybridgym_30repos": {
            **freeze(
                "hybridgym_30repos_full2036",
                sorted(line.strip() for line in (PROJECT / "data/splits/hybridgym_issuelocalize_30repos/all_cases_30repos.txt").read_text().splitlines() if line.strip()),
            ),
            "start_gate": str(QUEUE / "gate/verified_lite_gaia_all_models_methods_complete"),
        },
    }
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_contract": "each model-method arm performs a fresh Act run on every test ID; feedback is triggered only by failures from that arm's own fresh run",
        "methods": ["act_only", "agenttracer_v2", "llm_as_judge", "adamast_inspired", "mica_l1", "mica_l2", "mica_l3"],
        "datasets": datasets,
        "stage_order": ["swe_verified", "swe_lite", "gaia_validation", "hybridgym_30repos"],
        "hybrid_hard_gate": "all planned models and methods have complete binary results on Verified, Lite and GAIA",
        "training_contract": "skill/taxonomy training IDs must be disjoint from the union of the full500 and full300 SWE test IDs",
        "result_contract": "full-set end-to-end resolved/total; no baseline carry-forward and no historical unresolved-only denominator",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
