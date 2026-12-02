#!/usr/bin/env python3
"""Officially evaluate v5 pure-success retention before allowing full test90."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


CODE = Path("/root/MICA/code_ready")
ROOT = Path("/root/data1/experiments/qwen35_9b_l1_v5_pure_success_gate_20260924")
SNAPSHOT = Path("/root/data1/experiments/qwen35_9b_l1_v5_retention_official_eval_20260924")
PURE = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b"
    "/official_eval/evaluation/models"
)
MODELS = {
    "agentracer": "qwen35-9b-agenttracer-v2-test90",
    "llmjudge": "qwen35-9b-llm-as-judge-test90",
}
sys.path.insert(0, str(CODE / "scripts"))
from snapshot_qwen35_9b_l1_partial_eval import latest_rows, valid_patch  # noqa: E402


def progress() -> dict:
    state = {}
    for arm in MODELS:
        selected = json.loads((ROOT / arm / "pure_success_gate_ids.json").read_text())
        result_path = ROOT / arm / "generation/results.jsonl"
        rows = latest_rows(result_path) if result_path.is_file() else {}
        valid = sorted(k for k in selected if k in rows and valid_patch(rows[k])[0])
        state[arm] = {
            "selected": len(selected), "valid_patch": len(valid),
            "missing_or_invalid": sorted(set(selected) - set(valid)),
        }
    return state


def run() -> None:
    while True:
        state = progress()
        (ROOT / "gate_generation_progress.json").write_text(json.dumps(state, indent=2) + "\n")
        if all(row["valid_patch"] == row["selected"] for row in state.values()):
            break
        time.sleep(60)

    if not (SNAPSHOT / "overview.json").is_file():
        subprocess.run([
            "/usr/bin/python3", str(CODE / "scripts/snapshot_qwen35_9b_l1_partial_eval.py"),
            "--snapshot-root", str(SNAPSHOT), "--v5-gate-root", str(ROOT),
        ], check=True)
    evaluators = []
    for arm in MODELS:
        log = (SNAPSHOT / arm / "evaluator.log").open("a")
        child = subprocess.Popen([
            "bash", str(CODE / "scripts/launch_qwen35_9b_l1_v4_partial_eval.sh"),
            str(SNAPSHOT), arm,
        ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        evaluators.append((arm, child, log))
    for arm, child, log in evaluators:
        rc = child.wait()
        log.close()
        if rc:
            raise RuntimeError(f"{arm} official eval exit={rc}")

    decision = {"criterion": "every paired pure-method-success case officially resolved by v5",
                "arms": {}, "all_pass": True}
    for arm, pure_model in MODELS.items():
        expected = set(json.loads((ROOT / arm / "pure_success_gate_ids.json").read_text()))
        pure_status = PURE / pure_model / "status"
        if any(json.loads((pure_status / f"{case}.json").read_text())["status"] != "resolved"
               for case in expected):
            raise AssertionError(f"pure gate set changed for {arm}")
        info = json.loads((SNAPSHOT / "overview.json").read_text())["arms"][arm]
        status_dir = Path(info["eval_root"]) / "models" / info["model"] / "status"
        actual = {case: json.loads((status_dir / f"{case}.json").read_text())["status"]
                  if (status_dir / f"{case}.json").is_file() else "missing"
                  for case in expected}
        failures = {case: status for case, status in actual.items() if status != "resolved"}
        passed = not failures
        decision["arms"][arm] = {
            "pure_success_cases": len(expected),
            "v5_official_retained": len(expected) - len(failures),
            "pass": passed, "failures": failures,
        }
        decision["all_pass"] &= passed
    (ROOT / "gate_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2), flush=True)

    # A failing arm must not expand.  An arm passing the gate may run the
    # remaining cases with the identical frozen locator/MI/skills protocol.
    for arm, pure_model in MODELS.items():
        if not decision["arms"][arm]["pass"]:
            continue
        status_dir = PURE / pure_model / "status"
        all_cases = {p.stem for p in status_dir.glob("*.json")}
        done = set(json.loads((ROOT / arm / "pure_success_gate_ids.json").read_text()))
        remaining = sorted(all_cases - done)
        select = ROOT / arm / "after_gate_remaining_ids.json"
        select.write_text(json.dumps(remaining, indent=2) + "\n")
        env = os.environ.copy()
        env.update({
            "MICA_L1_V5_ROOT": str(ROOT),
            "MICA_L1_V5_SELECT": str(select),
            "MICA_L1_V5_EXP_TAG": f"qwen35-9b-{arm}-v5-after-retention-gate",
        })
        log = (ROOT / arm / "after_gate_launcher.log").open("a")
        child = subprocess.Popen([
            "bash", str(CODE / "scripts/launch_qwen35_9b_l1_v5_both_failed.sh"), arm,
        ], env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        (ROOT / arm / "after_gate_launcher.pid").write_text(f"{child.pid}\n")
        log.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "gate_supervisor_error.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise
