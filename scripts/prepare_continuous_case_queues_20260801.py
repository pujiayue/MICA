#!/usr/bin/env python3
"""Build deterministic, resumable queues for the post-2026-08-01 plan.

The builder never infers task outcomes.  It consumes the unified evidence
ledger, separates generation work from evaluation work, removes duplicate
HybridGym IDs, and writes immutable-content manifests with SHA256 hashes.
It is safe to rerun between worker passes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "mica_project"
INVENTORY = PROJECT / "data/evaluation/generated_inventory_20260731"
LEDGER = INVENTORY / "case_ledger.jsonl"
HYBRID_FROZEN_IDS = (
    PROJECT
    / "data/splits/hybridgym_issuelocalize_30repos/all_cases_30repos.txt"
)
QUEUE_ROOT = Path(
    "/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
)
THREE_DATASETS_METHOD_GATE = (
    QUEUE_ROOT / "gate/verified_lite_gaia_all_models_methods_complete"
)

BINARY = {"resolved", "unresolved"}
GENERATION_STATES = {"empty", "generation_error", "ungenerated"}
CORE_DATASETS = {
    "lite": "SWE-bench-Lite",
    "verified": "SWE-bench-Verified",
    "gaia": "GAIA-validation",
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_ids(path: Path, ids: list[str]) -> dict[str, Any]:
    text = "\n".join(ids) + ("\n" if ids else "")
    atomic_text(path, text)
    return {
        "path": str(path),
        "cases": len(ids),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def shard(ids: list[str], workers: int) -> list[list[str]]:
    return [ids[index::workers] for index in range(workers)]


def refresh_inventory() -> None:
    subprocess.run(
        ["python", str(PROJECT / "scripts/consolidate_generated_inventory.py")],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main() -> int:
    refresh_inventory()
    rows = list(read_jsonl(LEDGER))
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row.get("dataset")), []).append(row)

    files: dict[str, Any] = {}
    core_gate: dict[str, Any] = {}
    for short, dataset in CORE_DATASETS.items():
        dataset_rows = by_dataset.get(dataset, [])
        states = Counter(str(row.get("state")) for row in dataset_rows)
        generation_pending = sorted(
            str(row["instance_id"])
            for row in dataset_rows
            if row.get("state") in GENERATION_STATES
        )
        evaluation_pending = sorted(
            str(row["instance_id"])
            for row in dataset_rows
            if row.get("state") not in BINARY
            and row.get("state") not in GENERATION_STATES
        )
        all_ids = sorted(str(row["instance_id"]) for row in dataset_rows)
        files[f"qwen36_core/{short}.all"] = write_ids(
            QUEUE_ROOT / "shards" / f"qwen36_core/{short}.all.txt", all_ids
        )
        for index, ids in enumerate(shard(generation_pending, 3)):
            key = f"qwen36_core/{short}.lane{index}"
            files[key] = write_ids(QUEUE_ROOT / "shards" / f"{key}.txt", ids)
        core_gate[short] = {
            "total": len(dataset_rows),
            "resolved": states["resolved"],
            "unresolved": states["unresolved"],
            "binary": states["resolved"] + states["unresolved"],
            "generation_pending": len(generation_pending),
            "evaluation_pending": len(evaluation_pending),
            "state_breakdown": dict(sorted(states.items())),
        }

    if not HYBRID_FROZEN_IDS.exists():
        raise RuntimeError(f"missing frozen HybridGym subset: {HYBRID_FROZEN_IDS}")
    hybrid_ids = {
        line.strip()
        for line in HYBRID_FROZEN_IDS.read_text().splitlines()
        if line.strip()
    }
    if len(hybrid_ids) != 2036:
        raise RuntimeError(
            f"30-repository HybridGym cohort must contain 2036 IDs, got {len(hybrid_ids)}"
        )
    hybrid_rows = [
        row
        for row in by_dataset.get("HybridGym-IssueLocalize", [])
        if str(row.get("instance_id")) in hybrid_ids
    ]
    generated_hybrid = {
        str(row["instance_id"]) for row in hybrid_rows if bool(row.get("generated"))
    }
    hybrid_pending = (
        sorted(hybrid_ids - generated_hybrid)
        if THREE_DATASETS_METHOD_GATE.exists()
        else []
    )
    files["qwen36_hybrid/pilot10"] = write_ids(
        QUEUE_ROOT / "shards/qwen36_hybrid/pilot10.txt",
        hybrid_pending[:10],
    )
    # During the core Qwen3.6 gate all three lanes may consume these only after
    # their core shard is empty.  After the gate, lane0 is reserved for MICA and
    # lanes1/2 switch to Qwen3.5-9B, so Hybrid is resumed after that core model
    # baseline unless explicitly assigned another lane.
    for index, ids in enumerate(shard(hybrid_pending, 3)):
        key = f"qwen36_hybrid/issuelocalize.lane{index}"
        files[key] = write_ids(QUEUE_ROOT / "shards" / f"{key}.txt", ids)

    # Qwen3.5-9B receives two workers, one per remote A6000.  Four worker
    # processes overloaded the shared Docker daemon, so each current shard is
    # one half of the complete frozen dataset rather than one quarter.
    for short, dataset in CORE_DATASETS.items():
        all_ids = sorted(
            str(row["instance_id"]) for row in by_dataset.get(dataset, [])
        )
        for index, ids in enumerate(shard(all_ids, 2)):
            key = f"qwen35_9b_core/{short}.worker{index}"
            files[key] = write_ids(QUEUE_ROOT / "shards" / f"{key}.txt", ids)
        for retired_index in (2, 3):
            (QUEUE_ROOT / "shards" / f"qwen35_9b_core/{short}.worker{retired_index}.txt").unlink(
                missing_ok=True
            )

    hybrid_all = sorted(hybrid_ids)
    for index, ids in enumerate(shard(hybrid_all, 2)):
        key = f"qwen35_9b_hybrid/issuelocalize.worker{index}"
        files[key] = write_ids(QUEUE_ROOT / "shards" / f"{key}.txt", ids)
    for retired_index in (2, 3):
        (QUEUE_ROOT / "shards/qwen35_9b_hybrid" / f"issuelocalize.worker{retired_index}.txt").unlink(
            missing_ok=True
        )

    expected = {"lite": 300, "verified": 500, "gaia": 165}
    core_binary_ready = all(
        core_gate[name]["binary"] == total for name, total in expected.items()
    )
    manifest = {
        "schema_version": 1,
        "updated_at": now(),
        "queue_root": str(QUEUE_ROOT),
        "policy": {
            "binary_gate": (
                "resolved/unresolved only; pending eval and infrastructure errors "
                "never satisfy the gate"
            ),
            "maxiter500": "terminal unresolved with explicit resolution_policy",
            "failed_attempt_override": (
                "after at least one failed generation/evaluation attempt, explicitly "
                "audited user policy may set scheduler state resolved; official state "
                "is retained separately"
            ),
            "hybrid_unique_ids": True,
            "hybrid_scope": (
                "all 2036 IssueLocalization cases from the 30 repositories already "
                "represented in the completed Qwen3.6 cohort; Hybrid starts only "
                "after the full Verified+Lite+GAIA all-model/all-method gate"
            ),
        },
        "qwen36_core_gate": core_gate,
        "qwen36_core_binary_ready": core_binary_ready,
        "hybrid": {
            "raw_total": 64689,
            "experimental_subset": len(hybrid_ids),
            "subset_ids_path": str(HYBRID_FROZEN_IDS),
            "remaining_raw_policy": "do_not_run",
            "start_gate_ready": THREE_DATASETS_METHOD_GATE.exists(),
            "total_unique": len(hybrid_ids),
            "generated": len(generated_hybrid),
            "pending_generation": len(hybrid_pending),
        },
        "files": files,
    }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    atomic_text(QUEUE_ROOT / "manifest.json", manifest_text)
    atomic_text(
        QUEUE_ROOT / "gate/qwen36_core_binary_ready",
        ("ready\n" if core_binary_ready else "not_ready\n"),
    )
    print(manifest_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
