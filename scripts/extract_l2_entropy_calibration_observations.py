#!/usr/bin/env python3
"""Extract train-only candidate entropy rows for formal-L2 calibration."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def logits_metrics(candidate: dict) -> dict | None:
    for value in (candidate.get("probe_results") or {}).values():
        if not isinstance(value, dict):
            continue
        if value.get("_mock") is True or value.get("_approx") is True:
            raise ValueError("mock/approx logits evidence cannot calibrate formal L2")
        if "logits_entropy" not in value:
            continue
        k = int(value.get("entropy_k") or 0)
        if k <= 1:
            continue
        entropy = float(value["logits_entropy"])
        return {
            "logits_entropy": entropy,
            "entropy_k": k,
            "entropy_norm": float(value.get("entropy_norm", entropy / math.log(k))),
            "top1_prob": value.get("top1_prob"),
            "source": value.get("_source", "direct_topk_logprobs"),
        }
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = set(args.train_ids.read_text().split())
    latest: dict[str, dict] = {}
    for line in args.results.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = str(row.get("task_id") or "")
        if task_id in train:
            latest[task_id] = row

    observations: list[dict] = []
    for task_id, row in sorted(latest.items()):
        selected = str(row.get("error_step_id") or "")
        for candidate in row.get("candidate_analyses") or []:
            metrics = logits_metrics(candidate)
            if metrics is None:
                continue
            observations.append({
                "task_id": task_id,
                "step_id": str(candidate.get("step_id") or ""),
                "step_index": int(candidate.get("step_index") or -1),
                "is_error_step": str(candidate.get("step_id") or "") == selected,
                **metrics,
            })

    positives = sum(bool(row["is_error_step"]) for row in observations)
    negatives = len(observations) - positives
    if not observations or not positives or not negatives:
        raise SystemExit(
            f"formal L2 calibration needs positive and negative train candidates; "
            f"rows={len(observations)} positives={positives} negatives={negatives}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in observations))
    os.replace(temporary, args.output)
    print(json.dumps({"rows": len(observations), "positives": positives, "negatives": negatives}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
