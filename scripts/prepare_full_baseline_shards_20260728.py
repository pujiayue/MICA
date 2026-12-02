#!/usr/bin/env python3
"""Prepare non-overlapping, resumable Qwen3.6 baseline shards for three workers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "official_benchmarks/sources/openhands-benchmarks"
sys.path.insert(0, str(BENCH))

from benchmarks.swebench import constants
from benchmarks.utils.patch_utils import remove_files_from_patch


DEFAULT_QUEUE_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
)
HYBRID_ROOT = Path("/new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data")
GAIA_ROOT = Path("/new_disk1/jiayue_pu_data/datasets/GAIA")


def read_jsonl(path: Path) -> Iterable[dict]:
    try:
        source = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def production_patch(row: dict) -> str:
    test_result = row.get("test_result")
    patch = test_result.get("git_patch", "") if isinstance(test_result, dict) else ""
    if not patch:
        for key in ("model_patch", "git_patch", "patch", "diff"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                patch = value
                break
    return remove_files_from_patch(patch, constants.SETUP_FILES_TO_REMOVE)


def completed_swebench(root: Path) -> set[str]:
    completed: set[str] = set()
    if not root.exists():
        return completed
    for path in root.rglob("output.jsonl"):
        for row in read_jsonl(path):
            instance_id = row.get("instance_id") or row.get("id")
            if instance_id and production_patch(row).strip():
                completed.add(str(instance_id))
    for path in root.rglob("output_errors.jsonl"):
        for row in read_jsonl(path):
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            instance_id = row.get("instance_id") or row.get("id")
            if (
                instance_id
                and metadata.get("max_iterations") == 500
                and "MaxIterationsReached" in str(row.get("error") or "")
            ):
                completed.add(str(instance_id))
    return completed


def completed_gaia(root: Path) -> set[str]:
    completed: set[str] = set()
    if not root.exists():
        return completed
    for path in root.rglob("output.jsonl"):
        for row in read_jsonl(path):
            instance_id = row.get("instance_id") or row.get("id")
            if instance_id:
                completed.add(str(instance_id))
    return completed


def jsonl_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for row in read_jsonl(path):
        instance_id = row.get("instance_id")
        if instance_id:
            ids.append(str(instance_id))
    return ids


def parquet_ids(paths: Iterable[Path], column: str) -> list[str]:
    ids: list[str] = []
    for path in sorted(paths):
        frame = pd.read_parquet(path, columns=[column])
        ids.extend(frame[column].astype(str).tolist())
    return ids


def reserved_verified_ids() -> set[str]:
    reserved: set[str] = set()
    config_root = ROOT / "openhands_swebench_verified/config"
    for pattern in (
        "recovery_*_ready_20260728.txt",
        "recovery_*_continuation_20260728.txt",
    ):
        for path in config_root.glob(pattern):
            reserved.update(
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    return reserved


def write_shards(
    queue_root: Path,
    dataset: str,
    all_ids: list[str],
    completed: set[str],
    reserved: set[str] | None = None,
) -> dict[str, int]:
    reserved = reserved or set()
    pending = [
        instance_id
        for instance_id in all_ids
        if instance_id not in completed and instance_id not in reserved
    ]
    shard_dir = queue_root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = [pending[index::3] for index in range(3)]
    for index, shard in enumerate(shards):
        path = shard_dir / f"{dataset}.worker{index}.txt"
        path.write_text("\n".join(shard) + ("\n" if shard else ""), encoding="utf-8")
    return {
        "total": len(all_ids),
        "completed": len(set(all_ids) & completed),
        "reserved": len(set(all_ids) & reserved),
        "queued": len(pending),
        "worker0": len(shards[0]),
        "worker1": len(shards[1]),
        "worker2": len(shards[2]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-root", type=Path, default=DEFAULT_QUEUE_ROOT)
    args = parser.parse_args()
    queue_root = args.queue_root.resolve()
    queue_root.mkdir(parents=True, exist_ok=True)

    os.environ["HF_DATASETS_OFFLINE"] = "1"
    lite_ids = [
        str(item)
        for item in load_dataset(
            "princeton-nlp/SWE-bench_Lite", split="test"
        )["instance_id"]
    ]
    verified_ids = [
        str(item)
        for item in load_dataset(
            "princeton-nlp/SWE-bench_Verified", split="test"
        )["instance_id"]
    ]
    gaia_ids = parquet_ids(
        [GAIA_ROOT / "2023/validation/metadata.parquet"], "task_id"
    )
    depsearch_ids = jsonl_ids(
        HYBRID_ROOT / "hybrid_gym_dep_search/data/train.jsonl"
    )
    funcgen_ids = jsonl_ids(HYBRID_ROOT / "hybrid_gym_func_gen/data/train.jsonl")
    funclocalize_ids = jsonl_ids(
        HYBRID_ROOT / "hybrid_gym_func_localize/data/train.jsonl"
    )
    issuelocalize_ids = parquet_ids(
        (HYBRID_ROOT / "SWE-Gym-Raw/data").glob("train-*.parquet"),
        "instance_id",
    )

    lite_completed = completed_swebench(ROOT / "openhands_swebench_lite/runs")
    verified_completed = completed_swebench(ROOT / "openhands_swebench_verified/runs")
    gaia_completed = completed_gaia(
        Path("/new_disk1/jiayue_pu_data/gaia/outputs")
    )

    stats = {
        "lite": write_shards(
            queue_root, "lite", lite_ids, lite_completed
        ),
        "verified": write_shards(
            queue_root,
            "verified",
            verified_ids,
            verified_completed,
            reserved_verified_ids(),
        ),
        "gaia": write_shards(
            queue_root, "gaia", gaia_ids, gaia_completed
        ),
        "hybridgym_depsearch": write_shards(
            queue_root, "hybridgym_depsearch", depsearch_ids, set()
        ),
        "hybridgym_funcgen": write_shards(
            queue_root, "hybridgym_funcgen", funcgen_ids, set()
        ),
        "hybridgym_funclocalize": write_shards(
            queue_root, "hybridgym_funclocalize", funclocalize_ids, set()
        ),
        "hybridgym_issuelocalize": write_shards(
            queue_root, "hybridgym_issuelocalize", issuelocalize_ids, set()
        ),
    }
    manifest = {
        "created_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "workers": 3,
        "priority": [
            "verified",
            "gaia",
            "lite",
            "hybridgym_depsearch",
            "hybridgym_funcgen",
            "hybridgym_funclocalize",
            "hybridgym_issuelocalize",
        ],
        "stats": stats,
    }
    (queue_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
