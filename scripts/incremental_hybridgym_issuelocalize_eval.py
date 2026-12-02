#!/usr/bin/env python3
"""Continuously materialize official HybridGym IssueLocalize verdicts.

Inference and evaluation are deliberately decoupled: every completed final
``output.jsonl`` row is passed through the benchmark's official
``evaluate_instance`` implementation and receives one auditable status file.
Critic-attempt/error ledgers are retry queues, not model predictions, and must
never be converted into an empty prediction or a benchmark verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "official_benchmarks/sources/openhands-benchmarks"
sys.path.insert(0, str(BENCH))

from benchmarks.hybridgym_issuelocalize.eval_infer import evaluate_instance


DEFAULT_GENERATION_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
    "outputs/hybridgym_issuelocalize"
)
DEFAULT_EVAL_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
    "eval/hybridgym_issuelocalize_official"
)
DEFAULT_DATASET_ROOT = Path(
    "/new_disk1/jiayue_pu_data/datasets/Hybrid-Gym/data/SWE-Gym-Raw/data"
)

# Hybrid rows include full agent histories.  Keep only evaluator-required
# fields and reuse them until an output file actually changes.
_LATEST_ROWS_CACHE: dict[
    tuple[Path, frozenset[str] | None],
    tuple[tuple[tuple[str, int, int], ...], dict[str, tuple[Path, dict[str, Any]]]],
] = {}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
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


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def latest_rows(
    generation_root: Path,
    selected_ids: set[str] | None = None,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    paths = sorted(generation_root.rglob("output.jsonl"))
    signature = tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths
    )
    cache_key = (
        generation_root,
        frozenset(selected_ids) if selected_ids is not None else None,
    )
    cached = _LATEST_ROWS_CACHE.get(cache_key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    rows: dict[str, tuple[float, Path, dict[str, Any]]] = {}
    for path in paths:
        mtime = path.stat().st_mtime
        for row in read_jsonl(path):
            instance_id = row.get("instance_id") or row.get("id")
            if not isinstance(instance_id, str):
                continue
            if selected_ids is not None and instance_id not in selected_ids:
                continue
            compact_row = {
                "instance_id": instance_id,
                "test_result": row.get("test_result") or {},
                "error": row.get("error"),
            }
            current = rows.get(instance_id)
            if current is None or mtime >= current[0]:
                rows[instance_id] = (mtime, path, compact_row)
    result = {
        instance_id: (path, row)
        for instance_id, (_, path, row) in rows.items()
    }
    _LATEST_ROWS_CACHE[cache_key] = (signature, result)
    return result


def load_gold_patches(
    dataset_root: Path,
    selected_ids: set[str] | None = None,
) -> dict[str, str]:
    patches: dict[str, str] = {}
    for path in sorted(dataset_root.glob("train-*.parquet")):
        filters = None
        if selected_ids is not None:
            filters = [("instance_id", "in", sorted(selected_ids))]
        frame = pd.read_parquet(
            path,
            columns=["instance_id", "patch"],
            filters=filters,
        )
        for instance_id, patch in zip(frame["instance_id"], frame["patch"]):
            patches.setdefault(str(instance_id), str(patch or ""))
    return patches


def evaluate_once(
    generation_root: Path,
    eval_root: Path,
    gold_patches: dict[str, str],
    selected_ids: set[str] | None = None,
) -> Counter[str]:
    for instance_id, (source, row) in latest_rows(
        generation_root, selected_ids
    ).items():
        status_path = eval_root / safe_id(instance_id) / "status.json"
        if status_path.exists():
            try:
                if json.loads(status_path.read_text()).get("status") in {
                    "resolved",
                    "unresolved",
                }:
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        eval_row = dict(row)
        instance = eval_row.get("instance")
        if not isinstance(instance, dict):
            instance = {}
        instance = dict(instance)
        instance["patch"] = gold_patches.get(instance_id, "")
        eval_row["instance"] = instance
        result = evaluate_instance(eval_row)
        generated_patch = row.get("test_result", {}).get("git_patch", "")
        status = "resolved" if result.get("success") else "unresolved"
        atomic_json(
            status_path,
            {
                "instance_id": instance_id,
                "status": status,
                "evaluator": "benchmarks.hybridgym_issuelocalize.eval_infer.evaluate_instance",
                "localization": bool(result.get("localization")),
                "comments_only": bool(result.get("comments_only")),
                "empty_patch": not bool(str(generated_patch).strip()),
                "generation_error": str(row.get("error") or ""),
                "resolution_policy": "official_evaluation_of_final_generation",
                "source_output": str(source),
                "evaluated_at": now(),
            },
        )

    counts: Counter[str] = Counter()
    for path in eval_root.glob("*/status.json"):
        try:
            counts[json.loads(path.read_text()).get("status", "unknown")] += 1
        except (OSError, json.JSONDecodeError):
            counts["invalid_status"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-root", type=Path, default=DEFAULT_GENERATION_ROOT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--select",
        type=Path,
        default=None,
        help="Optional frozen instance-id manifest; outputs outside it are ignored.",
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    selected_ids = None
    if args.select is not None:
        selected_ids = {
            line.strip()
            for line in args.select.read_text().splitlines()
            if line.strip()
        }
    generated_ids = set(
        latest_rows(args.generation_root.resolve(), selected_ids)
    )
    gold_patches = load_gold_patches(args.dataset_root.resolve(), generated_ids)
    while True:
        counts = evaluate_once(
            args.generation_root.resolve(),
            args.eval_root.resolve(),
            gold_patches,
            selected_ids,
        )
        print(f"[{now()}] hybrid_official_statuses={dict(counts)}", flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
