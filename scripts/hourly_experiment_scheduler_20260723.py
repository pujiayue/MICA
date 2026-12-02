#!/usr/bin/env python3
"""Hourly conservative scheduler for the 2026-07-23 MICA experiment plan.

The scheduler is intentionally narrow: it monitors the currently approved
Lite/Verified jobs, restarts only known resumable jobs, and never starts
skills-on test experiments before the same-dataset skill gate exists.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/new_disk1/jiayue_pu_data/code_ready")
MICA = ROOT / "mica_project"
LOG_ROOT = MICA / "logs" / "hourly_scheduler_20260723"
STATUS_JSONL = LOG_ROOT / "status.jsonl"
SCHED_LOG = LOG_ROOT / "scheduler.log"

LITE_M1_TARGET = 25
LITE_A1_TARGET = 25
LITE_A1_EXP = "lite_a1_qwen36_8014_clean_v2_20260724"
LITE_TRAIN_TARGET = 200
LITE_BASELINE_RECOVERY_RUN_ID = "lite_baseline_remaining299_local8010_20260724_0945"
LITE_BASELINE_RECOVERY_TARGET = 84
LITE_TRAIN_RUN_ID = "lite_train200_baseline_local8010_20260723_233337"
LITE_TRAIN_QUEUE = ROOT / "openhands_swebench_lite" / "runs" / "queues" / "swebench_lite_train200_queue.jsonl"
LITE_TRAIN_OUTPUT = (
    ROOT
    / "openhands_swebench_lite"
    / "runs"
    / "predictions"
    / f"qwen36_openhands_{LITE_TRAIN_RUN_ID}.jsonl"
)
LITE_TRAIN_LOG_DIR = (
    ROOT
    / "openhands_swebench_lite"
    / "runs"
    / "queue_logs"
    / f"qwen36_{LITE_TRAIN_RUN_ID}"
)
LITE_TRAIN_CONFIG = ROOT / "openhands_swebench_lite" / "config" / "openhands_qwen36_local_8010_lite_train.toml"
LITE_BASELINE_RECOVERY_OUTPUT = (
    ROOT
    / "openhands_swebench_lite"
    / "runs"
    / "predictions"
    / f"qwen36_openhands_{LITE_BASELINE_RECOVERY_RUN_ID}.jsonl"
)
VERIFIED_RUN_ID = "verified_baseline_159api_incremental_requeue_20260724"
VERIFIED_QUEUE = ROOT / "openhands_swebench_verified" / "runs" / "queues" / "swebench_verified_500_queue.jsonl"
VERIFIED_OUTPUT = ROOT / "openhands_swebench_verified" / "runs" / "predictions" / "qwen36_openhands_verified_qwen36_verified_baseline_159api_20260723_220755.jsonl"
VERIFIED_LOG_DIR = ROOT / "openhands_swebench_verified" / "runs" / "queue_logs" / "qwen36_verified_baseline_incremental_requeue_20260724"
VERIFIED_EVAL_ROOT = ROOT / "openhands_swebench_verified" / "runs" / "official_qwen36_verified_baseline_incremental_eval"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1,183.174.228.159"
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def shell(cmd: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return run(["bash", "-lc", cmd], timeout=timeout)


def log_line(message: str) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with SCHED_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{now_iso()}] {message}\n")


def jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def completed_prediction_count(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("generation_status") == "completed":
                count += 1
    return count


def latest_lite_m1_results() -> Path | None:
    paths = [
        Path(p)
        for p in glob.glob(
            str(MICA / "data" / "evaluation" / "ca_rewind_lite_m1_qwen36_8014_clean_20260723_*" / "results.jsonl")
        )
    ]
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def latest_prefixed_results(prefix: str) -> Path | None:
    paths = [
        Path(p)
        for p in glob.glob(str(MICA / "data" / "evaluation" / f"ca_rewind_{prefix}_*" / "results.jsonl"))
    ]
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def pgrep(pattern: str) -> list[str]:
    proc = shell(f"pgrep -af {pattern!r} || true", timeout=10)
    lines = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        if "pgrep -af" in line or "hourly_experiment_scheduler_20260723.py" in line:
            continue
        lines.append(line)
    return lines


def api_ok(url: str) -> bool:
    proc = shell(f"curl -sS --max-time 5 -H 'Authorization: Bearer token-mica' {url}/models >/dev/null", timeout=8)
    return proc.returncode == 0


def gpu_snapshot() -> list[str]:
    proc = run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=20,
    )
    if proc.returncode != 0:
        return [proc.stderr.strip()]
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def start_lite_train_baseline() -> str:
    LITE_TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = f"""
cd {ROOT}
export RUN_ID={LITE_TRAIN_RUN_ID}
export QUEUE={LITE_TRAIN_QUEUE}
export OUTPUT={LITE_TRAIN_OUTPUT}
export LOG_DIR={LITE_TRAIN_LOG_DIR}
export OPENHANDS_CONFIG={LITE_TRAIN_CONFIG}
export OPENHANDS_SWEBENCH_BENCHMARK=lite
export OPENHANDS_SWEBENCH_RUNS={ROOT}/openhands_swebench_lite/runs
export DOCKER_HOST=unix:///tmp/xdg-run-1016/docker.sock
export XDG_RUNTIME_DIR=/tmp/xdg-run-1016
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
bash {ROOT}/openhands_swebench_lite/scripts/run_qwen36_officialdocker_queue.sh >> {LITE_TRAIN_LOG_DIR}/driver.log 2>&1
"""
    shell(f"setsid -f bash -lc {json.dumps(cmd)}", timeout=10)
    return "started LITE-TRAIN-B0 resume queue on local 8010"


def start_lite_m1() -> str:
    latest = latest_lite_m1_results()
    resume = f"--resume-results {latest}" if latest and latest.exists() else ""
    log_dir = MICA / "logs" / "lite_clean_m1_8014_20260723"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = f"""
cd {MICA}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
python3 scripts/run_ca_rewind_loop.py \
  --config experiments/final_3layer/config_ca_qwen_8014_lite_clean_m1.yaml \
  --traj-dir data/trajectories/lite_clean_m1_8014_20260723 \
  --task-file data/evaluation/lite_clean_m1_8014_20260723/task_ids.json \
  --skills-dir data/skills_frozen/empty_for_m1 \
  --memory-dir data/evaluation/lite_clean_m1_8014_20260723/memory_m1 \
  --library data/skills/library.json \
  --locator direct_llm_v2 \
  --max-rounds 5 \
  --swebench-only \
  --no-skill-evol \
  --freeze-skills \
  --exp-tag lite_m1_qwen36_8014_clean_20260723 \
  {resume} >> logs/lite_clean_m1_8014_20260723/run.log 2>&1
"""
    shell(f"setsid -f bash -lc {json.dumps(cmd)}", timeout=10)
    return f"started LITE-M1 resume on 8014 resume={latest or 'none'}"


def start_verified_requeue() -> str:
    VERIFIED_LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = f"""
cd {ROOT}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export OPENHANDS_SWEBENCH_BENCHMARK=verified
export OPENHANDS_SWEBENCH_RUNS={ROOT}/openhands_swebench_verified/runs
export OPENHANDS_CONFIG={ROOT}/openhands_swebench_lite/config/openhands_qwen36_local.toml
export RUN_ID={VERIFIED_RUN_ID}
export QUEUE={VERIFIED_QUEUE}
export OUTPUT={VERIFIED_OUTPUT}
export LOG_DIR={VERIFIED_LOG_DIR}
export PYTHON={ROOT}/agent_safety/OpenHands/.venv/bin/python
export REQUEUE_FAILED=1
export MAX_RETRIES=3
bash {ROOT}/openhands_swebench_lite/scripts/run_qwen36_officialdocker_queue.sh >> {VERIFIED_LOG_DIR}/driver.log 2>&1
"""
    shell(f"setsid -f bash -lc {json.dumps(cmd)}", timeout=10)
    return f"started VERIFIED-B0 incremental requeue run={VERIFIED_RUN_ID}"


def check_once(autostart: bool = True) -> dict:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    lite_m1_results = latest_lite_m1_results()
    lite_a1_results = latest_prefixed_results(LITE_A1_EXP)
    lite_m1_done = jsonl_count(lite_m1_results) if lite_m1_results else 0
    lite_a1_done = jsonl_count(lite_a1_results) if lite_a1_results else 0
    lite_train_done = completed_prediction_count(LITE_TRAIN_OUTPUT)
    lite_baseline_recovery_done = completed_prediction_count(LITE_BASELINE_RECOVERY_OUTPUT)
    verified_done = completed_prediction_count(VERIFIED_OUTPUT)
    status = {
        "time": now_iso(),
        "gpu": gpu_snapshot(),
        "api": {
            "local_8010": api_ok("http://127.0.0.1:8010/v1"),
            "local_8014": api_ok("http://127.0.0.1:8014/v1"),
            "remote159_8010": api_ok("http://127.0.0.1:18010/v1"),
        },
        "process": {
            "lite_m1": pgrep("lite_m1_qwen36_8014_clean_20260723|run_ca_rewind_loop.py|mica_worker_"),
            "lite_a1_v2": pgrep(f"{LITE_A1_EXP}|mica_worker_"),
            "lite_baseline_recovery": pgrep("lite_baseline_remaining299_local8010_20260724_0945|lite_baseline_requeue_20260724|run_generation_instance.py.*openhands_swebench_lite"),
            "lite_train_b0": pgrep(LITE_TRAIN_RUN_ID),
            "verified_baseline": pgrep("qwen36_verified_baseline_159api_20260723_220755|verified_baseline_incremental_requeue|run_generation_instance.py.*openhands_swebench_verified"),
            "verified_incremental_eval": pgrep("incremental_eval_prediction_file.*openhands_swebench_verified"),
            "vllm_8010": pgrep("vllm serve .*--port 8010"),
            "vllm_8014": pgrep("vllm serve .*--port 8014"),
        },
        "progress": {
            "lite_m1_results": str(lite_m1_results) if lite_m1_results else None,
            "lite_m1_done": lite_m1_done,
            "lite_m1_target": LITE_M1_TARGET,
            "lite_a1_results": str(lite_a1_results) if lite_a1_results else None,
            "lite_a1_done": lite_a1_done,
            "lite_a1_target": LITE_A1_TARGET,
            "lite_train_output": str(LITE_TRAIN_OUTPUT),
            "lite_train_completed_predictions": lite_train_done,
            "lite_train_target": LITE_TRAIN_TARGET,
            "lite_baseline_recovery_output": str(LITE_BASELINE_RECOVERY_OUTPUT),
            "lite_baseline_recovery_completed_predictions": lite_baseline_recovery_done,
            "lite_baseline_recovery_target": LITE_BASELINE_RECOVERY_TARGET,
            "verified_output": str(VERIFIED_OUTPUT),
            "verified_completed_predictions": verified_done,
            "verified_target": 500,
            "verified_incremental_eval_root": str(VERIFIED_EVAL_ROOT),
        },
        "actions": [],
        "gates": {
            "lite_skill": "blocked_until_LITE-TRAIN-B0_and_train_CA_recovery_complete",
            "skills_on_test": "do_not_start_before_same_dataset_frozen_skill_manifest",
        },
    }

    if autostart:
        if status["api"]["local_8014"] and lite_m1_done < LITE_M1_TARGET and not status["process"]["lite_m1"]:
            action = start_lite_m1()
            status["actions"].append(action)
            log_line(action)
        baseline_recovery_active_or_needed = (
            lite_baseline_recovery_done < LITE_BASELINE_RECOVERY_TARGET
            or bool(status["process"]["lite_baseline_recovery"])
        )
        if (
            status["api"]["local_8010"]
            and lite_train_done < LITE_TRAIN_TARGET
            and not status["process"]["lite_train_b0"]
            and not baseline_recovery_active_or_needed
        ):
            action = start_lite_train_baseline()
            status["actions"].append(action)
            log_line(action)
        if (
            status["api"]["remote159_8010"]
            and verified_done < 500
            and not status["process"]["verified_baseline"]
        ):
            action = start_verified_requeue()
            status["actions"].append(action)
            log_line(action)

    with STATUS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(status, ensure_ascii=False) + "\n")
    log_line(
        "status "
        f"lite_m1={lite_m1_done}/{LITE_M1_TARGET} "
        f"lite_a1={lite_a1_done}/{LITE_A1_TARGET} "
        f"lite_baseline_recovery={lite_baseline_recovery_done}/{LITE_BASELINE_RECOVERY_TARGET} "
        f"lite_train={lite_train_done}/{LITE_TRAIN_TARGET} "
        f"verified_b0={verified_done}/500 "
        f"actions={status['actions'] or 'none'}"
    )
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=3600)
    parser.add_argument("--no-autostart", action="store_true")
    args = parser.parse_args()

    while True:
        check_once(autostart=not args.no_autostart)
        if not args.daemon:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
