#!/usr/bin/env python3
"""Evaluate each completed row in a prediction JSONL as soon as it appears."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WATCHER = ROOT / "openhands_swebench_lite/scripts/incremental_eval_completed_cases.py"
spec = importlib.util.spec_from_file_location("lite_incremental_watcher", WATCHER)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot import {WATCHER}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def rows(path: Path) -> list[dict]:
    result = []
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            result.append(value)
    return result


def clean_generation(row: dict) -> bool:
    markers = row.get("generation_error_markers") or []
    if markers:
        return False
    log_path = Path(str(row.get("openhands_log", "")))
    if not log_path.exists() or str(row.get("model_patch", "")).strip():
        return True
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return not any(marker in text for marker in (
        "STATUS$ERROR", "ERROR_LLM_INTERNAL_SERVER_ERROR", "RemoteProtocolError",
        "InternalServerError", "Traceback (most recent call)", "CUDA out of memory",
        "Connection refused", "ReadTimeout", "RetryError", "Exception while running agent",
        "Failed to start runtime", "exit code 252", "Agent reached maximum iteration",
        "MaxIterationsReached", "maximum iterations", "max iterations reached",
        "reached the iteration limit",
    ))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_file", type=Path)
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    module.EVAL_ROOT = args.eval_root
    seen_generation_rows: set[tuple[str, str]] = set()
    while True:
        for row in rows(args.prediction_file):
            instance_id = row.get("instance_id")
            status = row.get("generation_status")
            key = (str(instance_id), str(row.get("timestamp", "")))
            if not isinstance(instance_id, str) or status != "completed" or not clean_generation(row) or key in seen_generation_rows:
                continue
            module.evaluate_one(args.prediction_file.parent, row, args.dataset, args.split, 1800)
            case_status = args.eval_root / module.safe_id(instance_id) / "status.json"
            try:
                final_status = json.loads(case_status.read_text()).get("status")
            except Exception:
                final_status = None
            # Keep retrying harness failures; only official resolved/unresolved
            # is terminal for a prediction row.
            if final_status in {"resolved", "unresolved"}:
                seen_generation_rows.add(key)
        print(f"[{module.now()}] prediction_file={args.prediction_file} evaluated_rows={len(seen_generation_rows)}", flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
