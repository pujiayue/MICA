#!/usr/bin/env python3
"""Freeze two current-step L2 monitoring thresholds from train observations only.

Quantiles are explicit protocol inputs, not tuned on held-out test results.
Only normal (non-error) train steps define the two risk boundaries; callers
must separately validate escalation/intervention precision on held-out dev.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from mica.evaluation.adaptive_current_step_l2 import AdaptiveCurrentStepConfig


METRICS = {
    "entropy_norm": ("entropy_norm", True),
    "entropy_delta": ("entropy_delta", True),
    "top1_prob": ("top1_probability", False),
    "top1_top2_margin": ("top1_top2_margin", False),
    "goal_alignment": ("goal_alignment", False),
    "goal_alignment_delta": ("goal_alignment_delta", False),
}


def percentile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("threshold calibration has no train observations")
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--train-ids", type=Path, required=True)
    p.add_argument("--test-ids", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--threshold1-negative-quantile", type=float, required=True)
    p.add_argument("--threshold2-negative-quantile", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    q1, q2 = args.threshold1_negative_quantile, args.threshold2_negative_quantile
    if not 0.5 <= q1 < q2 < 1:
        raise SystemExit("require 0.5 <= threshold1 quantile < threshold2 quantile < 1")
    train = set(args.train_ids.read_text().split())
    test = set(args.test_ids.read_text().split())
    if train & test or not train or not test:
        raise SystemExit("invalid frozen train/test split")
    rows = json.loads(args.observations.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise SystemExit("observations must be a nonempty JSON list")
    for row in rows:
        if row["task_id"] not in train or row["task_id"] in test:
            raise SystemExit("test or unknown case entered L2 calibration")
        if not row.get("probe_complete") or row.get("probe_metrics", {}).get("_mock") \
                or row.get("probe_metrics", {}).get("_approx"):
            raise SystemExit("non-real MI probe entered L2 calibration")
    thresholds = {}
    counts = {}
    for phase in ("explore", "edit", "test"):
        normal = [row for row in rows if row["execution_phase"] == phase
                  and not row["is_error_step"]]
        if len(normal) < 10:
            raise SystemExit(f"too few normal train observations for phase {phase}")
        levels = {}
        for label, q in (("threshold1", q1), ("threshold2", q2)):
            levels[label] = {
                name: percentile([row[source] for row in normal], q if high else 1 - q)
                for name, (source, high) in METRICS.items()
            }
        thresholds[phase] = levels
        counts[phase] = len(normal)
    config = AdaptiveCurrentStepConfig(
        model=args.model, dataset=args.dataset, execution_phase="phase_aware",
        phase_thresholds=thresholds,
        calibration_split="train",
    )
    config.formal_ready()
    manifest = {
        **asdict(config),
        "calibration_key": dict(model=args.model, dataset=args.dataset,
                                execution_phase="phase_aware"),
        "source_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
        "train_membership_sha256": hashlib.sha256(
            args.train_ids.read_bytes()).hexdigest(),
        "test_membership_sha256": hashlib.sha256(
            args.test_ids.read_bytes()).hexdigest(),
        "train_id_count": len(train),
        "test_id_count": len(test),
        "threshold1_negative_quantile": q1,
        "threshold2_negative_quantile": q2,
        "normal_train_observations_by_phase": counts,
        "limitation": (
            "Train-only quantiles; thresholds require independent dev assessment. "
            "No held-out test result was used to select quantiles."
        ),
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != payload:
        raise SystemExit("refusing to overwrite a frozen L2 calibration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(json.dumps({"normal_train_by_phase": counts, "output": str(args.output)}))


if __name__ == "__main__":
    main()
