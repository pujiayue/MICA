"""Offline L2/L3 validation using a recorded real SWE-bench case."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mica.evaluation.three_layer_scheduler import (  # noqa: E402
    CAMonitorResult, CAVerdict, L2RuntimeScheduler, L3ExperienceInjector,
    StepRuntimeSignal, prepend_l3_instructions,
)

DEFAULT_TRAJECTORY = (
    PROJECT_ROOT
    / "data/trajectories/official_qwen36_round_sensitivity_exports_20260723_2058"
    / "django__django-13551_1067f6e7.jsonl"
)


def _load_jsonl(path: Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return (
        next(row for row in rows if row["record_type"] == "meta"),
        [row for row in rows if row["record_type"] == "step"],
    )


def _exit_code(observation: str) -> int | None:
    match = re.search(r"\[exit_code=(-?\d+)\]", observation)
    return int(match.group(1)) if match else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument(
        "--library", type=Path,
        default=PROJECT_ROOT / "data/skills/library_meta_e57a.json",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    meta, steps = _load_jsonl(args.trajectory)
    target = next(
        step for step in steps
        if "can't open file" in step.get("observation", "").lower()
    )
    bundle = L3ExperienceInjector(args.library, max_chars=4000).build_for_case(
        meta["task_id"]
    )
    instructions = prepend_l3_instructions("BASE ACT AGENT INSTRUCTIONS", bundle)
    rewind_calls: list[dict] = []
    record = L2RuntimeScheduler().process_step(
        StepRuntimeSignal(
            target["step_id"], target["step_index"], target["action_type"],
            target["action_content"], target["observation"],
            _exit_code(target["observation"]),
        ),
        lambda *_: CAMonitorResult(
            CAVerdict.STEP_ERROR,
            "The test runner path is wrong; locate the repository runner before retrying.",
        ),
        lambda step, feedback: rewind_calls.append(
            {"rollback_step": step, "feedback": feedback}
        ) or True,
    )
    leakage = meta["task_id"] in bundle.source_task_ids
    report = {
        "validation_scope": "offline_scheduler_on_recorded_real_case",
        "no_new_benchmark_result_claimed": True,
        "trajectory": str(args.trajectory),
        "case_id": meta["task_id"],
        "real_step": {
            key: target[key] for key in (
                "step_id", "step_index", "action_type", "action_content", "observation"
            )
        },
        "l3": {
            "injected_before_case": True,
            "instruction_chars": len(instructions),
            "experience_names": list(bundle.experience_names),
            "source_benchmark": bundle.source_benchmark,
            "target_leakage": leakage,
        },
        "l2": record.to_dict(),
        "rewind_dispatches": rewind_calls,
        "passed": record.triggered and record.ca_verdict == "step_error"
        and record.rollback_step == target["step_index"]
        and record.rerun_success is True and not leakage,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
