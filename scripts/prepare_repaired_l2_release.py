#!/usr/bin/env python3
"""Train-only re-fit for grouped signals, preserving the previous release.

Cached real probes are reused only after trajectory hashes and train membership
match. Sampled weak-label diagnostics are NOT full-trajectory gate FPR estimates.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from mica.act_agent.trajectory_recorder import TrajectoryRecorder
from mica.evaluation.new_l2_live_runtime import execution_phase, observation_consistency, observation_exit_code
from mica.evaluation.three_layer_scheduler import MultiSignalGateConfig, SequentialMultiMIGate, StepRuntimeSignal


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile(values, q):
    values = sorted(values)
    index = (len(values)-1)*q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi]-values[lo])*(index-lo)


def signal(row):
    return StepRuntimeSignal(
        step_id=row["step_id"], step_index=row["step_index"], action_type="terminal",
        action_content="cached_train_action", logits_entropy=row["entropy_norm"]*math.log(20),
        entropy_k=20, top1_prob=row["top1_probability"], top1_top2_margin=row["top1_top2_margin"],
        entropy_delta=row["entropy_delta"], goal_alignment=row["goal_alignment"],
        goal_alignment_delta=row["goal_alignment_delta"], execution_phase=row["execution_phase"],
        tool_observation_consistency=row["tool_observation_consistency"],
        environment_error=row["environment_error"], test_failure=row["test_failure"],
        repeated_action=row["repeated_action"])


def diagnostics(rows, cfg):
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    for row in rows:
        gate = SequentialMultiMIGate(cfg)
        u, c, hard = gate._signals(signal(row))
        families = set()
        for name in u+c:
            families.add("probability" if name in {"entropy", "entropy_delta", "low_top1_probability", "low_top1_top2_margin"}
                         else "attention" if name in {"low_goal_alignment", "goal_alignment_drop"}
                         else "environment" if name in {"environment_error", "test_failure", "tool_observation_inconsistency"}
                         else name)
        prediction = hard or len(families) >= 2
        counts[("t" if prediction == bool(row["is_error_step"]) else "f") + ("p" if prediction else "n")] += 1
    return {**counts, "fpr": counts["fp"]/max(1, counts["fp"]+counts["tn"]),
            "precision": counts["tp"]/max(1, counts["tp"]+counts["fp"]),
            "recall": counts["tp"]/max(1, counts["tp"]+counts["fn"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--frozen-split", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    train = set((args.frozen_split/"train150.txt").read_text().split())
    test = set((args.frozen_split/"test150.txt").read_text().split())
    assert train.isdisjoint(test) and len(train) == len(test) == 150
    original = json.loads((args.source/"frozen_multisignal_gate.json").read_text())
    rows, trajectories = [], {}
    for line in (args.source/"observations.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["task_id"] in train and row["task_id"] not in test
        assert row["probe_complete"] and not row["probe_metrics"].get("_mock") and not row["probe_metrics"].get("_approx")
        task = row["task_id"]
        path = args.frozen_split/"train_trajectories"/(task+".jsonl")
        if task not in trajectories:
            assert digest(path) == row["trajectory_sha256"]
            trajectories[task] = {s.step_index:s for s in TrajectoryRecorder.load(path)[1]}
        step = trajectories[task][row["step_index"]]
        row["execution_phase"] = execution_phase(step)
        row["tool_observation_consistency"] = observation_consistency(step)
        code = observation_exit_code(step.observation)
        row["environment_error"] = code is not None and code != 0
        row["test_failure"] = row["environment_error"] and row["execution_phase"] == "test"
        rows.append(row)
    fit = [r for r in rows if int(hashlib.sha256(r["task_id"].encode()).hexdigest(),16)%5 != 0]
    dev = [r for r in rows if r not in fit]
    specs = {"entropy_threshold":("entropy_norm",True), "entropy_delta_threshold":("entropy_delta",True),
             "top1_probability_threshold":("top1_probability",False),
             "top1_top2_margin_threshold":("top1_top2_margin",False),
             "goal_alignment_threshold":("goal_alignment",False),
             "goal_alignment_delta_threshold":("goal_alignment_delta",False)}
    candidates = []
    for q in (.9,.95,.975,.99):
        thresholds = {}
        for phase in ("explore","edit","test"):
            negatives = [r for r in fit if not r["is_error_step"] and r["execution_phase"]==phase]
            if len(negatives)<5:
                negatives = [r for r in fit if not r["is_error_step"]]
            thresholds[phase] = {name:quantile([r[key] for r in negatives],q if high else 1-q)
                                 for name,(key,high) in specs.items()}
            thresholds[phase]["tool_observation_consistency_threshold"] = 0.0
        cfg = MultiSignalGateConfig(**original["calibration_key"], phase_thresholds=thresholds,
            repair_revision="v2", max_strong_interventions=10, cooldown_steps=4,
            inspection_cooldown_steps=4, min_steps_before_soft_inspect=8, redo_action_limit=8)
        diag = diagnostics(fit,cfg)
        candidates.append((diag["fpr"]<=.1,diag["recall"],-diag["fpr"],q,cfg,diag))
    admissible = [c for c in candidates if c[0]]
    if not admissible:
        raise RuntimeError("train-only combined-family false-positive constraint not met; no release")
    _,_,_,q,cfg,diag = max(admissible,key=lambda c:c[:4])
    cfg.formal_ready()
    manifest = {**asdict(cfg), "calibration_key":original["calibration_key"],
        "schema_version":3,"selected_negative_quantile":q,
        "source_manifest_sha256":digest(args.source/"frozen_multisignal_gate.json"),
        "source_observations_sha256":digest(args.source/"observations.jsonl"),
        "train_membership_sha256":digest(args.frozen_split/"train150.txt"),
        "test_membership_sha256":digest(args.frozen_split/"test150.txt"),
        "fit_diagnostics":diag,"dev_diagnostics":diagnostics(dev,cfg),
        "fit_cases":len({r['task_id'] for r in fit}),"dev_cases":len({r['task_id'] for r in dev}),
        "observation_count":len(rows), "budget_source":"user-requested maximum 10; not fitted on test outcomes",
        "limitation":"sampled GT-assisted weak labels; per-sample family gate metrics, NOT full online sequence FPR; sequence/cooldown/window/redo limits are preregistered engineering settings",
        "sequence_window":3,"sequence_required":2,"locator_window_steps":8}
    args.output.mkdir(parents=True,exist_ok=True)
    for name,value in (("frozen_multisignal_gate.json",manifest),("normalized_train_observations.json",rows)):
        target=args.output/name
        text=json.dumps(value,indent=2,sort_keys=True)+"\n"
        if target.exists() and target.read_text()!=text:
            raise RuntimeError("refusing to overwrite frozen calibration")
        target.write_text(text)
    print(json.dumps({"fit":diag,"dev":manifest["dev_diagnostics"],"q":q,"n":len(rows)}))


if __name__ == "__main__":
    main()
