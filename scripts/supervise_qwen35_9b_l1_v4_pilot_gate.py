#!/usr/bin/env python3
"""Evaluate v4 priority cases and resume the rest only after a paired gate.

The gate is intentionally conservative: both arms must retain every pure
success in the v3-failed pilot and the combined v3-inherited plus v4 result
must recover at least one pure-unresolved case.
Official eval errors or pending cases never count as success.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

CODE = Path("/root/MICA/code_ready")
V4 = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_l1_failed_only_v4_20260924")
V3_EVAL = Path("/root/data1/experiments/qwen35_9b_l1_verbatim_v3_partial_eval_20260924_1014")
SNAPSHOT = Path("/root/data1/experiments/qwen35_9b_l1_v4_priority_eval_20260924")
sys.path.insert(0, str(CODE / "scripts"))
from snapshot_qwen35_9b_l1_partial_eval import latest_rows, valid_patch  # noqa: E402


def priority_ready() -> tuple[bool, dict]:
    progress = {}
    for arm in ("agentracer", "llmjudge"):
        selected = json.loads((V4 / arm / "pure_success_v3_failed.json").read_text())
        results = V4 / arm / "generation/results.jsonl"
        rows = latest_rows(results) if results.is_file() else {}
        valid = [task_id for task_id in selected if task_id in rows and valid_patch(rows[task_id])[0]]
        progress[arm] = {"valid": len(valid), "required": len(selected)}
    return all(row["valid"] == row["required"] for row in progress.values()), progress


def run() -> None:
    V4.mkdir(parents=True, exist_ok=True)
    while True:
        ready, progress = priority_ready()
        (V4 / "pilot_progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        if ready:
            break
        time.sleep(60)

    if not (SNAPSHOT / "overview.json").is_file():
        subprocess.run([
            "/usr/bin/python3", str(CODE / "scripts/snapshot_qwen35_9b_l1_partial_eval.py"),
            "--snapshot-root", str(SNAPSHOT), "--v4-root", str(V4),
            "--v3-eval-root", str(V3_EVAL),
        ], check=True)

    children = []
    for arm in ("agentracer", "llmjudge"):
        log = (SNAPSHOT / arm / "evaluator.log").open("a")
        child = subprocess.Popen([
            "bash", str(CODE / "scripts/launch_qwen35_9b_l1_v4_partial_eval.sh"),
            str(SNAPSHOT), arm,
        ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        children.append((arm, child, log))
    for arm, child, log in children:
        rc = child.wait()
        log.close()
        if rc != 0:
            raise RuntimeError(f"{arm} official eval exited {rc}; full v4 stays paused")

    completed = subprocess.run([
        "/usr/bin/python3", str(CODE / "scripts/compare_qwen35_9b_l1_partial_eval.py"),
        str(SNAPSHOT),
    ], check=True, capture_output=True, text=True)
    report = json.loads(completed.stdout)
    v3_completed = subprocess.run([
        "/usr/bin/python3", str(CODE / "scripts/compare_qwen35_9b_l1_partial_eval.py"),
        str(V3_EVAL),
    ], check=True, capture_output=True, text=True)
    v3_report = json.loads(v3_completed.stdout)
    arm_gate = {}
    for arm, row in report.items():
        required = progress[arm]["required"]
        combined_new_recovery = v3_report[arm]["new_recovery"] + row["new_recovery"]
        arm_gate[arm] = bool(
            row["regressed"] == 0
            and row["retained"] == required
            and combined_new_recovery > 0
            and row["eval_error"] == 0
            and row["pending"] == 0
        )
    gate = {"paired_official_result": report,
            "v3_inherited_new_recovery": {
                arm: row["new_recovery"] for arm, row in v3_report.items()
            },
            "arm_gate": arm_gate,
            "resume_full_v4": all(arm_gate.values())}
    (V4 / "pilot_gate_report.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["resume_full_v4"]:
        return

    # The priority launchers exit after all their selected cases are valid.
    # Give their per-arm flock locks time to release before resuming full v4.
    time.sleep(30)
    for arm in ("agentracer", "llmjudge"):
        log = (V4 / arm / "full_after_gate.log").open("a")
        subprocess.Popen([
            "bash", str(CODE / "scripts/launch_qwen35_9b_l1_v4_failed_only.sh"), arm,
        ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env={k: v for k, v in os.environ.items()
                                         if k != "MICA_L1_V4_SELECT"})
        log.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        (V4 / "pilot_gate_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        raise
