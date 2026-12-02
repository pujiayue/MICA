#!/usr/bin/env python3
"""Run the Qwen3.6 Act-only baseline on Verified-test with the official SDK.

Each case is generated independently. A non-empty production patch marks normal
generation complete. MaxIterationsReached at 500 is a terminal unresolved
baseline outcome whose captured patch/conversation is passed to CA Rewind.
Infrastructure and empty-patch failures remain retryable.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "official_benchmarks/sources/openhands-benchmarks"
sys.path.insert(0, str(BENCH))

from benchmarks.swebench import constants
from benchmarks.utils.patch_utils import remove_files_from_patch

DEFAULT_SELECT = ROOT / "openhands_swebench_verified/config/verified_test_150_20260725.txt"
DEFAULT_OUTPUT = ROOT / "openhands_swebench_verified/runs/official_qwen36_verified_test_recovery_20260725"
DEFAULT_CONFIG = ".llm_config/qwen36_local_mica_docker.json"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return [str(item) for item in data]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def patch_text(row: dict[str, Any]) -> str:
    test_result = row.get("test_result")
    if isinstance(test_result, dict) and isinstance(test_result.get("git_patch"), str):
        return test_result["git_patch"]
    for key in ("model_patch", "git_patch", "patch", "diff"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def production_patch_text(row: dict[str, Any]) -> str:
    patch = patch_text(row)
    if not patch.strip():
        return ""
    return remove_files_from_patch(patch, constants.SETUP_FILES_TO_REMOVE)


def completed_ids(output_root: Path) -> set[str]:
    done: set[str] = set()
    for output in output_root.rglob("output.jsonl"):
        for row in read_jsonl(output):
            instance_id = row.get("instance_id")
            if isinstance(instance_id, str) and production_patch_text(row).strip():
                done.add(instance_id)
    return done


def maxiter500_ids(output_root: Path) -> set[str]:
    done: set[str] = set()
    for errors in output_root.rglob("output_errors.jsonl"):
        for row in read_jsonl(errors):
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            if (
                isinstance(row.get("instance_id"), str)
                and metadata.get("max_iterations") == 500
                and "MaxIterationsReached" in str(row.get("error") or "")
            ):
                done.add(row["instance_id"])
    return done


def load_state(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def save_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def runner_env(docker_host: str, xdg_runtime_dir: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DOCKER_HOST"] = docker_host
    env["XDG_RUNTIME_DIR"] = xdg_runtime_dir
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["OPENHANDS_SUPPRESS_BANNER"] = "1"
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(key, None)
    return env


def newest_case_result(output_root: Path, note: str, instance_id: str) -> tuple[str, str]:
    run_dirs = sorted(
        (path for path in output_root.rglob("*") if path.is_dir() and note in path.name),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        for row in read_jsonl(run_dir / "output.jsonl"):
            if row.get("instance_id") != instance_id:
                continue
            if production_patch_text(row).strip():
                return "success", ""
            return "empty_patch", "official output became empty after production-diff filtering"
        for row in read_jsonl(run_dir / "output_errors.jsonl"):
            if row.get("instance_id") != instance_id:
                continue
            error = str(row.get("error") or "")
            return ("max_iterations" if "MaxIterationsReached" in error else "generation_error"), error
    return "missing_output", "runner produced neither output.jsonl nor output_errors.jsonl row"


def run_case(
    instance_id: str,
    max_iterations: int,
    llm_config: str,
    output_root: Path,
    select_dir: Path,
    log_dir: Path,
    wall_timeout: int,
    docker_host: str,
    xdg_runtime_dir: str,
) -> tuple[str, str, int]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = instance_id.replace("__", "_").replace("/", "_")
    note = f"qwen36_act_only_verified_test_{safe_id}_maxiter{max_iterations}_{stamp}"
    select_file = select_dir / f"{safe_id}_{stamp}.txt"
    select_file.write_text(instance_id + "\n", encoding="utf-8")
    log_path = log_dir / f"{note}.log"
    cmd = [
        str(BENCH / ".venv/bin/python"),
        "-m",
        "benchmarks.swebench.run_infer",
        llm_config,
        "--dataset",
        "princeton-nlp/SWE-bench_Verified",
        "--split",
        "test",
        "--workspace",
        "docker",
        "--max-iterations",
        str(max_iterations),
        "--num-workers",
        "1",
        "--note",
        note,
        "--output-dir",
        str(output_root),
        "--n-critic-runs",
        "1",
        "--critic",
        "finish_with_production_patch",
        "--select",
        str(select_file),
        "--max-retries",
        "0",
    ]
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"[{now()}] command={' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=BENCH,
            env=runner_env(docker_host, xdg_runtime_dir),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=wall_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                returncode = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                returncode = proc.wait()
            return "runner_timeout", f"wall timeout after {wall_timeout}s", returncode
    status, detail = newest_case_result(output_root, note, instance_id)
    return status, detail, returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, default=DEFAULT_SELECT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--llm-config", default=DEFAULT_CONFIG)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--wall-timeout", type=int, default=28800)
    parser.add_argument("--retry-sleep", type=int, default=30)
    parser.add_argument(
        "--docker-host",
        default="unix:///tmp/xdg-run-1016-datasets/docker.sock",
    )
    parser.add_argument("--xdg-runtime-dir", default="/tmp/xdg-run-1016-datasets")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    select_dir = output_root / "_case_selects"
    log_dir = output_root / "_runner_logs"
    # Local and remote shards run concurrently. A shared state file makes their
    # atomic .tmp replacement race and can terminate either queue worker.
    state_path = output_root / f"recovery_state_{args.select.stem}.json"
    legacy_state_path = output_root / "recovery_state.json"
    select_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ids = read_ids(args.select.resolve())
    state = load_state(state_path)
    if not state:
        state = load_state(legacy_state_path)
    done = completed_ids(output_root) | maxiter500_ids(output_root)
    queue = [instance_id for instance_id in ids if instance_id not in done]
    print(f"[{now()}] verified_official_recovery total={len(ids)} done={len(done & set(ids))} pending={len(queue)}", flush=True)

    while queue:
        instance_id = queue.pop(0)
        case_state = state.setdefault(
            instance_id,
            {"attempts": 0, "max_iterations": args.max_iterations},
        )
        max_iterations = int(case_state.get("max_iterations", args.max_iterations))
        print(
            f"[{now()}] launch instance={instance_id} attempt={int(case_state.get('attempts', 0)) + 1} "
            f"max_iterations={max_iterations}",
            flush=True,
        )
        status, detail, returncode = run_case(
            instance_id,
            max_iterations,
            args.llm_config,
            output_root,
            select_dir,
            log_dir,
            args.wall_timeout,
            args.docker_host,
            args.xdg_runtime_dir,
        )
        case_state["attempts"] = int(case_state.get("attempts", 0)) + 1
        case_state["last_status"] = status
        case_state["last_returncode"] = returncode
        case_state["last_detail"] = detail[:2000]
        case_state["updated_at"] = now()
        if status == "max_iterations" and max_iterations >= args.max_iterations:
            case_state["last_status"] = "max_iterations_500_unresolved"
        save_state(state_path, state)
        print(
            f"[{now()}] attempt_done instance={instance_id} status={status} rc={returncode} "
            f"next_max_iterations={case_state.get('max_iterations', max_iterations)}",
            flush=True,
        )
        if status not in {"success", "max_iterations"}:
            queue.append(instance_id)
            time.sleep(args.retry_sleep)

    print(f"[{now()}] verified_official_recovery complete total={len(ids)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
