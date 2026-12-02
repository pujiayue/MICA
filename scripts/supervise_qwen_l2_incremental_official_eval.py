#!/usr/bin/env python3
"""Resume frozen Qwen L2 partial official evals without competing DinD jobs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


CODE = Path("/root/MICA/code_ready")
BASE = Path("/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916")
ROOT = BASE / "new_l2_official_eval/incremental_20260919T1132"
FINAL_EVAL = BASE / "new_l2_official_eval/evaluation"
PAIR = ROOT / "evaluation"
ARMS = (
    ("new_l2_agentracer", "qwen35-4b-new-l2-agentracer-test150", "agentracer_only"),
    ("new_l2_llm_judge", "qwen35-4b-new-l2-llmjudge-test150", "llmjudge_only"),
)


def active_pid(path: Path) -> int | None:
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def latest_results(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("task_id"):
            rows[str(row["task_id"])] = row
    return rows


def complete(row: dict) -> bool:
    return row.get("generation_complete") is True and (
        bool(str(row.get("final_patch") or "").strip())
        or row.get("terminal_unresolved") is True
    )


def frozen_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"frozen partial eval artifact changed: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def stage_single_arm(arm: str, model: str, suffix: str, paired: set[str]) -> Path:
    root = ROOT / suffix
    select = root / "select.json"
    if select.is_file():
        selected = json.loads(select.read_text(encoding="utf-8"))
    else:
        test_ids = [
            line.strip() for line in (
                CODE / "data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt"
            ).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        rows = latest_results(BASE / arm / "generation/results.jsonl")
        selected = [task for task in test_ids if task not in paired and complete(rows.get(task, {}))]
        if not selected:
            raise RuntimeError(f"no completed single-arm cases for {arm}")
        frozen_write(select, json.dumps(selected, indent=2) + "\n")

    prediction_path = root / "predictions" / model / "predictions.jsonl"
    if not prediction_path.is_file():
        rows = {}
        for line in (BASE / arm / "generation/predictions.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            rows[str(item["instance_id"])] = item
        results = latest_results(BASE / arm / "generation/results.jsonl")
        predictions = []
        for task in selected:
            result, prediction = results.get(task, {}), rows.get(task)
            if not complete(result) or prediction is None:
                raise RuntimeError(f"selected case is not complete: {arm} {task}")
            if prediction.get("model_name_or_path") != model or (
                str(prediction.get("model_patch") or "")
                != str(result.get("final_patch") or "")
            ):
                raise RuntimeError(f"prediction differs from result: {arm} {task}")
            predictions.append(prediction)
        frozen_write(
            prediction_path,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
        )
    manifest = {
        "schema_version": 1,
        "arm": arm,
        "model": model,
        "case_count": len(selected),
        "selection_sha256": hashlib.sha256(select.read_bytes()).hexdigest(),
        "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    }
    frozen_write(root / "SNAPSHOT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return root


def start(root: Path, models: list[str]) -> None:
    evaluation = root / "evaluation"
    if (evaluation / "OFFICIAL_COMPLETE").exists() or active_pid(evaluation / "supervisor.pid"):
        return
    environment = os.environ.copy()
    environment.update({
        "SELECT": str(root / ("select_paired.json" if root == ROOT else "select.json")),
        "PREDICTIONS_ROOT": str(root / "predictions"),
        "OUTPUT_ROOT": str(evaluation),
        "MODELS": ",".join(models),
        "EVAL_MODEL_WORKERS": "2" if len(models) == 2 else "1",
    })
    evaluation.mkdir(parents=True, exist_ok=True)
    with (evaluation / "queue.log").open("ab") as log:
        process = subprocess.Popen(
            ["bash", str(CODE / "scripts/supervise_mica_official_eval_group.sh")],
            cwd=CODE, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, env=environment,
        )
    (evaluation / "queue.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    print(f"started {root.name} pid={process.pid} models={models}")


def stop_partial_for_full() -> None:
    import signal

    for root in (ROOT, *(ROOT / suffix for _, _, suffix in ARMS)):
        pid = active_pid(root / "evaluation/supervisor.pid")
        if pid is None:
            continue
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        if "supervise_mica_official_eval_group.sh" not in command or os.getpgid(pid) != pid:
            raise RuntimeError(f"refusing to stop unowned partial evaluator {pid}")
        os.killpg(pid, signal.SIGTERM)
        print(f"stopped partial evaluator {pid}: full150 eval has priority")


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "incremental_supervisor.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if active_pid(FINAL_EVAL / "supervisor.pid") or (FINAL_EVAL / "OFFICIAL_COMPLETE").exists():
            stop_partial_for_full()
            return
        paired = set(json.loads((ROOT / "select_paired.json").read_text(encoding="utf-8")))
        staged = [stage_single_arm(arm, model, suffix, paired) for arm, model, suffix in ARMS]
        if not (PAIR / "OFFICIAL_COMPLETE").exists():
            start(ROOT, [model for _, model, _ in ARMS])
            return
        for root, (_, model, _) in zip(staged, ARMS, strict=True):
            if not (root / "evaluation/OFFICIAL_COMPLETE").exists():
                start(root, [model])
                return
        print("all frozen partial Qwen L2 official evals complete")


if __name__ == "__main__":
    main()
