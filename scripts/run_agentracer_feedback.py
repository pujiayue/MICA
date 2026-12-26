"""AgenTracer paper §5.3, adapted to a single-actor SWE task.

The new episode receives only the original task and the latest explanation.
The paired MIRCA benchmark in run_swe.py has a different, frozen protocol.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))


def public_task(task, feedback):
    if not feedback.strip():
        raise ValueError("missing explanation")
    # Never copy grader metadata, hints, patches or previous tool logs.
    fields = {k: task[k] for k in ("instance_id", "repo", "base_commit", "problem_statement")}
    fields["problem_statement"] += "\n\nFeedback on the previous failed episode:\n" + feedback
    return fields


def tests(value):
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("invalid test specification")
    return value


def main():
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
    from mirca.error_locator.agentracer import AgenTracerProvider, check_actor, feedback_rounds

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectory", "tasks", "config", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--dataset", choices=["lite", "verified"], required=True)
    parser.add_argument("--smoke-one-round", action="store_true", help="interface check only")
    args = parser.parse_args()
    meta, steps = TrajectoryRecorder.load(args.trajectory)
    if not re.fullmatch(r"[A-Za-z0-9_-]+__[A-Za-z0-9_.-]+", meta.task_id):
        parser.error("invalid SWE task ID")
    cfg = yaml.safe_load(args.config.read_text())["llm"]
    check_actor(meta, cfg["act_agent"])
    tracer = AgenTracerProvider(cfg["agentracer"])
    rows = [r for r in json.loads(args.tasks.read_text()) if r["instance_id"] == meta.task_id]
    if (
        len(rows) != 1
        or not rows[0]["problem_statement"].strip()
        or rows[0]["problem_statement"] not in meta.task_description
    ):
        parser.error("one task matching the input issue is required")
    task = rows[0]
    f2p, p2p = tests(task["FAIL_TO_PASS"]), tests(task["PASS_TO_PASS"])
    if not f2p or not task.get("test_patch") or not task.get("version"):
        parser.error("missing external evaluation metadata")
    if (
        not any(os.getenv(k) == "1" for k in ("MIRCA_BUILDKIT_ONLY", "MIRCA_BUILDKIT_VALIDATION"))
        or os.getenv("MIRCA_OFFICIAL_TESTSPEC_VALIDATION", "1") != "1"
    ):
        parser.error("enable official BuildKit TestSpec grading as in README")
    from scripts.run_ca_rewind_loop import validate_patch_in_instance_image

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    limit = 1 if args.smoke_one_round else 3
    protocol = dict(
        mode="feedback_smoke" if args.smoke_one_round else "iterative_feedback",
        tracer=tracer.identity,
        actor=meta.model,
        initial_steps=len(steps),
        case=meta.task_id,
        dataset=args.dataset,
        round_limit=limit,
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    number = 0

    def run_episode(task_id, feedback):
        nonlocal number
        number += 1
        folder = out / f"episode-{number}"
        folder.mkdir()
        job = folder / "task.json"
        job.write_text(json.dumps([public_task(task, feedback)]))
        # Reuse the plain actor in a fresh interpreter, without any VEP library.
        subprocess.run(
            [
                sys.executable,
                str(HERE / "run_vep_case.py"),
                "--source",
                "Base",
                "--tasks",
                str(job),
                "--task-id",
                task_id,
                "--config",
                str(args.config),
                "--benchmark",
                "swebench_" + args.dataset,
                "--output-dir",
                str(folder),
            ],
            check=True,
        )
        row = json.loads((folder / "result.json").read_text())
        if (
            row.get("infrastructure_error")
            or row.get("runner_error")
            or row.get("injected_experiences")
        ):
            raise RuntimeError(f"actor not usable, see {folder}")
        path = Path(row["trajectory_path"])
        nxt, _ = TrajectoryRecorder.load(path)
        if nxt.task_id != task_id or feedback not in nxt.task_description:
            raise RuntimeError("previous feedback missing from episode input")
        patch = row["final_patch"]
        passed, log, infra = validate_patch_in_instance_image(
            task_id, patch, task["test_patch"], f2p, p2p, task
        )
        (folder / "grader.log").write_text(log or "")
        if infra:
            raise RuntimeError(f"external validation unavailable, see {folder}")
        (folder / "outcome.json").write_text(
            json.dumps(
                dict(
                    round=number,
                    steps=row["total_steps"],
                    patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),
                    passed=passed,
                    feedback_in_task=True,
                ),
                indent=2,
            )
        )
        return path, passed

    history = feedback_rounds(args.trajectory, tracer, run_episode, max_rounds=limit)
    (out / "rounds.json").write_text(json.dumps(history, indent=2))
    print(
        f"{protocol['mode']} finished {len(history)} rounds, external pass = {history[-1]['resolved']}"
    )


if __name__ == "__main__":
    main()
