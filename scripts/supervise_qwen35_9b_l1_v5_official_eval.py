#!/usr/bin/env python3
"""Start CPU official eval after both small v5 arms have valid patches."""

import json
from pathlib import Path
import subprocess
import sys
import time

CODE = Path("/root/MICA/code_ready")
ROOT = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_l1_best_of_v3_v4_v5_20260924")
SNAPSHOT = Path("/root/data1/experiments/qwen35_9b_l1_v5_official_eval_20260924")
sys.path.insert(0, str(CODE / "scripts"))
from snapshot_qwen35_9b_l1_partial_eval import latest_rows, valid_patch  # noqa: E402


def progress() -> dict:
    result = {}
    for arm in ("agentracer", "llmjudge"):
        ids = json.loads((ROOT / arm / "selected_both_failed.json").read_text())
        path = ROOT / arm / "generation/results.jsonl"
        rows = latest_rows(path) if path.is_file() else {}
        valid = [item for item in ids if item in rows and valid_patch(rows[item])[0]]
        result[arm] = {"valid": len(valid), "selected": len(ids)}
    return result


def run() -> None:
    while True:
        state = progress()
        (ROOT / "v5_generation_progress.json").write_text(json.dumps(state, indent=2) + "\n")
        if all(row["valid"] == row["selected"] for row in state.values()):
            break
        time.sleep(60)

    if not (SNAPSHOT / "overview.json").is_file():
        subprocess.run([
            "/usr/bin/python3", str(CODE / "scripts/snapshot_qwen35_9b_l1_partial_eval.py"),
            "--snapshot-root", str(SNAPSHOT), "--v5-root", str(ROOT),
        ], check=True)

    evaluators = []
    for arm in ("agentracer", "llmjudge"):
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
        if rc != 0:
            raise RuntimeError(f"{arm} official eval exited {rc}")

    manifest = json.loads((ROOT / "selection_manifest.json").read_text())
    result = {"reporting_label": "oracle_best_of_v3_v4_plus_v5_targeted_retry",
              "arms": {}}
    for arm in ("agentracer", "llmjudge"):
        overview = json.loads((SNAPSHOT / "overview.json").read_text())["arms"][arm]
        summary = json.loads((Path(overview["eval_root"]) / "summary.json").read_text())
        model = summary["models"][overview["model"]]
        if not summary["all_binary"]:
            raise RuntimeError(f"{arm} official eval has pending/error cases: {model}")
        inherited = manifest["arms"][arm]["oracle_best_resolved"]
        result["arms"][arm] = {
            "inherited_oracle_best_v3_v4_resolved": inherited,
            "v5_official_resolved_from_both_failed": model["resolved"],
            "combined_resolved_on_v3_snapshot": inherited + model["resolved"],
            "v3_snapshot_cases": manifest["arms"][arm]["v3_snapshot_cases"],
            "pending_v4_official_outside_v5": manifest["arms"][arm]["pending_v4_official"],
        }
    (ROOT / "v5_official_combined_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "v5_official_supervisor_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n"
        )
        raise
