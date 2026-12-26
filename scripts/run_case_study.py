"""Measure Appendix D once and replay paired arms with identical inputs."""

import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_study import Arm, command, evaluate, options, report, ledger
from scripts.study_protocol import bind, ids, sha, pin_suite
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.error_locator.agentracer import verify, check_actor
from mirca.evaluation.source_ablation import (
    ACTOR,
    ARMS,
    CARD,
    CASE_CUTOFF,
    validate_spec,
    readings,
    scorer,
    validate_readings,
)


def prepare(a):
    spec = validate_spec(json.loads(a.case_spec.read_text()))
    if spec.setdefault("skill_excerpt_chars", 50) != 50:
        raise ValueError("Appendix D uses the first 50 characters of each applicable procedure")
    task_id = spec["task_id"]
    cfg = yaml.safe_load(a.config.read_text())["llm"]
    act = cfg["act_agent"]
    if (
        act["model"].removeprefix("openai/") != ACTOR
        or act.get("temperature") != 1
        or act.get("top_p") != 0.95
        or act.get("max_tokens") != 8192
        or act.get("act_max_iterations", 500) != 500
    ):
        raise ValueError("requires the Appendix D actor and sampling settings")
    if (
        ids(a.select) != {task_id}
        or task_id not in ids(a.all_test_ids)
        or ids(a.all_test_ids) & ids(a.train_ids)
    ):
        raise ValueError("wrong Appendix D cohort")
    rows = [json.loads(x) for x in a.at.read_text().splitlines() if x.strip()]
    (row,) = [x for x in rows if x["task_id"] == task_id]
    (trace,) = [
        p
        for p in a.trajectories.glob("*.jsonl")
        if TrajectoryRecorder.load(p)[0].trajectory_id == row["trajectory_id"]
    ]
    meta, steps = TrajectoryRecorder.load(trace)
    check_actor(meta, act)
    verify(row, meta, steps, cfg["agentracer"])
    if (
        meta.task_id != task_id
        or meta.success is not False
        or row["error_step_index"] != spec["step"]
    ):
        raise ValueError("expected an actual failure at the same frozen step")
    (obs,) = [s.observation for s in steps if s.step_index == spec["source_index"]]
    quote = a.excerpt.read_text().strip() if a.excerpt else obs.strip()
    if not quote or quote not in obs:
        raise ValueError("supply a verbatim excerpt from the selected earlier observation")
    info = dict(
        card=CARD,
        actor=ACTOR,
        **spec,
        case_spec_sha256=sha(a.case_spec),
        diagnosis=row["locate_reason"],
        quote=quote,
        trajectory_sha256=sha(trace),
        attribution_sha256=sha(a.at),
        config_sha256=sha(a.config),
        cutoff=CASE_CUTOFF,
    )
    return info, act, meta.task_description


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--at", type=Path, required=True)
    p.add_argument(
        "--case-spec", type=Path, required=True, help="private pre-repair case specification"
    )
    p.add_argument("--excerpt", type=Path)
    p.add_argument("--measure-only", action="store_true")
    a = p.parse_args()
    arms = [Arm(name, cutoff=CASE_CUTOFF) for name in ARMS]
    if a.stage != "plan":
        pin_suite(a, {"AgenTracer": a.at})
    if a.stage == "report":
        result = report(a, ["AgenTracer"], arms, single_case=True)
        print(json.dumps(result, indent=2))
        return
    info, act, task = prepare(a)
    root = a.output_dir
    if a.stage == "run":
        if os.environ.get("MIRCA_SERVING_PRECISION") not in {"bf16", "bfloat16"}:
            raise ValueError("confirm bf16 service precision before the run")
        bind(root / "before_replay.json", info)
        measurement = root / "sequence.json"
        if not measurement.exists():
            raw = readings(
                task,
                info["diagnosis"],
                info["quote"],
                scorer(act),
                hypotheses=info["hypotheses"],
                source_index=info["source_index"],
            )
            validate_readings(raw)
            bind(measurement, {"input": sha(root / "before_replay.json"), "readings": raw})
        obj = json.loads(measurement.read_text())
        if obj["input"] != sha(root / "before_replay.json"):
            raise ValueError("stale source scores")
        vals = obj["readings"]
        validate_readings(vals)
        print("Two shifts in nats per token", [v["shift"] for v in vals])
        if a.measure_only:
            return
        if vals[0]["shift"] * vals[1]["shift"] <= 0:
            raise ValueError("no consistent shift. No guided comparison possible")
    shared = None
    for arm in arms:
        packet = root / (arm.name + ".json")
        directory = root / "AgenTracer" / arm.name
        cmd = command(a, "AgenTracer", a.at, arm, directory, packet)
        if a.stage == "plan":
            print(json.dumps(cmd))
        elif a.stage == "eval":
            evaluate(a, directory)
        else:
            bind(packet, {**info, "arm": arm.name, "readings": vals})
            if not (directory / "evaluation.json").is_file() and not ledger(
                directory, {info["task_id"]}
            ):
                subprocess.run(cmd, check=True)
            (row,) = [
                json.loads(x)
                for x in (directory / "results.jsonl").read_text().splitlines()
                if x.strip()
            ]
            evidence = row["redo_evidence_audit"]["source_ablation"]
            if (
                not row["rounds"]
                or row.get("error")
                or row.get("final_failure_reason") == "infrastructure"
            ):
                raise RuntimeError(f"incomplete generation in {directory}")
            current = (
                row["localization_immutable_digest"],
                evidence["matched_skills"],
                evidence["readings"],
            )
            if shared is not None and current != shared:
                raise ValueError("unpaired arms")
            shared = current
            print(arm.name, "actual skill matches", evidence["matched_skills"])


if __name__ == "__main__":
    main()
