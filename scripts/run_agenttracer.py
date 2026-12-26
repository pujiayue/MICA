"""Generate one immutable, unassisted AgenTracer answer for both SWE arms."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.error_locator.agentracer import AgenTracerProvider, check_actor, digest, messages, verify


def run(args):
    meta, steps = TrajectoryRecorder.load(args.trajectory)
    if args.prompt_only:
        return dict(source="prompt_preview", messages=messages(meta, steps))
    llm = yaml.safe_load(args.config.read_text())["llm"]
    check_actor(meta, llm["act_agent"])
    cfg = llm["agentracer"]
    if args.frozen:
        selected = [
            row
            for row in map(json.loads, filter(str.strip, args.frozen.read_text().splitlines()))
            if row.get("task_id") == meta.task_id
        ]
        if len(selected) != 1:
            raise ValueError("need exactly one matching frozen row")
        row = selected[0]
    else:
        provider = AgenTracerProvider(cfg)
        attr = provider.analyze(meta, steps)
        row = dict(
            record_kind="diagnosis_only",
            task_id=meta.task_id,
            trajectory_id=meta.trajectory_id,
            feedback_method=provider.name,
            feedback_model=provider.model,
            agentracer_identity=provider.identity,
            attribution_input_sha256=digest(meta, steps),
            ground_truth_assisted=False,
            error_step_id=attr.error_step_id,
            error_step_index=attr.error_step_index,
            locate_reason=attr.reason,
            locator_raw_output=attr.raw_output,
            rounds=[dict(round_num=1, error_step_id=attr.error_step_id, ca_feedback=attr.feedback)],
        )
    verify(row, meta, steps, cfg)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--config", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt-only", action="store_true")
    group.add_argument("--frozen", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if not args.config and not args.prompt_only:
        p.error("--config is required for attribution and verifying a frozen record")
    try:
        if args.output.exists():
            raise FileExistsError(str(args.output))
        row = run(args)
        with args.output.open("x") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (ValueError, KeyError, OSError, yaml.YAMLError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
