#!/usr/bin/env python3
"""Seal the baseline-failure cohort and AdaMAST checkpoints for a new L1 run."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.evaluation.feedback_baselines import AdaMASTFeedbackProvider


def ids(path: Path) -> set[str]:
    values = json.loads(path.read_text()) if path.suffix == ".json" else path.read_text().split()
    if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"expected an ID list: {path}")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate IDs: {path}")
    return set(values)


def trajectories(directory: Path, selected: set[str]) -> dict[str, Path]:
    indexed = {}
    for path in sorted(directory.glob("*.jsonl")):
        # Some historical exports use the bare instance ID and others append
        # an underscore and a short trajectory hash.
        case = path.stem if path.stem in selected else path.stem.rsplit("_", 1)[0]
        if case in selected:
            if case in indexed:
                raise ValueError(f"ambiguous trajectory for {case}: {directory}")
            indexed[case] = path
    if set(indexed) != selected:
        raise ValueError(f"missing trajectories in {directory}: {sorted(selected - indexed.keys())}")
    return indexed


def seal(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"frozen inputs changed: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(content)
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_text() != content:
            raise
    finally:
        temporary.unlink()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["swe_lite", "swe_verified"])
    for name in ("train-ids", "test-ids", "train-failed", "test-failed", "train-trajectories",
                 "test-trajectories", "taxonomy", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--model", default="Qwen3.5-4B")
    args = parser.parse_args()
    train, test = ids(args.train_ids), ids(args.test_ids)
    train_failed, test_failed = ids(args.train_failed), ids(args.test_failed)
    expected = (150, 150) if args.dataset == "swe_lite" else (350, 50)
    if (len(train), len(test)) != expected or train & test:
        raise ValueError("unexpected or overlapping frozen cohort")
    if not train_failed or not test_failed or train_failed - train or test_failed - test:
        raise ValueError("failure subsets must be nonempty and belong to their frozen splits")
    training = trajectories(args.train_trajectories, train_failed)
    testing = trajectories(args.test_trajectories, test_failed)
    provider = AdaMASTFeedbackProvider({"model": args.model, "formal_test_ids": sorted(test)}, args.taxonomy)
    if set(provider.taxonomy.get("source_task_ids", [])) != train_failed:
        raise ValueError("taxonomy must be induced from the exact training failure cohort")
    if str(provider.taxonomy.get("model", "")).rstrip("/").rsplit("/", 1)[-1].lower() != args.model.lower():
        raise ValueError("taxonomy source model does not match the experiment model")

    ledger = []
    for case, path in testing.items():
        meta, steps = TrajectoryRecorder.load(path)
        if meta.task_id != case:
            raise ValueError(f"trajectory metadata disagrees with its task: {path}")
        result = provider.analyze(meta, steps)
        ledger.append({
            "task_id": case,
            "trajectory_id": meta.trajectory_id,
            "trajectory_sha256": sha(path),
            "taxonomy_sha256": sha(args.taxonomy),
            "feedback_method": result.provider,
            "feedback_model": result.model,
            "error_step_id": result.error_step_id,
            "error_step_index": result.error_step_index,
            "locate_reason": result.reason,
            "error_type": "other",
            "locator_raw_output": result.raw_output,
            "rounds": [{"error_step_id": result.error_step_id, "ca_feedback": result.feedback}],
        })
    seal(args.output / "localizations.jsonl", "".join(json.dumps(row) + "\n" for row in ledger))
    for split, cohort in (("train", training), ("test", testing)):
        seal(args.output / f"{split}_failed.json", json.dumps(sorted(cohort), indent=2) + "\n")
    manifest = {
        "dataset": args.dataset,
        "model": args.model,
        "train": len(train), "test": len(test), "train_test_overlap": len(train & test),
        "train_failed": len(training), "test_failed": len(testing),
        "train_split_sha256": sha(args.train_ids), "test_split_sha256": sha(args.test_ids),
        "taxonomy_sha256": sha(args.taxonomy),
        "localization_sha256": sha(args.output / "localizations.jsonl"),
        "checkpoint_policy": provider.name,
        "training_trajectory_sha256": {case: sha(path) for case, path in training.items()},
    }
    seal(args.output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "training_trajectory_sha256"}))


if __name__ == "__main__":
    main()
