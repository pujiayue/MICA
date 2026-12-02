#!/usr/bin/env python3
"""Hourly watchdog for the corrected Lite/Verified official baselines."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "mica_project/logs/official_baseline_watchdog_20260725"
LITE_SCRIPT = ROOT / "openhands_swebench_lite/scripts/run_official_299_generation_recovery_chunks_20260720.sh"
EVAL_SCRIPT = ROOT / "openhands_swebench_lite/scripts/incremental_eval_completed_cases.py"
VERIFIED_SCRIPT = ROOT / "openhands_swebench_lite/scripts/run_official_verified_test_recovery_20260725.py"
VERIFIED_SELECT = ROOT / "openhands_swebench_verified/config/verified_test_150_20260725.txt"
VERIFIED_LOCAL_SELECT = ROOT / "openhands_swebench_verified/config/verified_test_local_gpu01_75_20260725.txt"
VERIFIED_REMOTE_SELECT = ROOT / "openhands_swebench_verified/config/verified_test_159_vllm_75_20260725.txt"
VERIFIED_OUTPUT = ROOT / "openhands_swebench_verified/runs/official_qwen36_verified_test_recovery_20260725"
VERIFIED_EVAL = ROOT / "openhands_swebench_verified/runs/official_qwen36_verified_test_incremental_eval_20260725"
LITE_EVAL = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_incremental_eval"
LITE_LOCK_DIR = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery_chunks/locks"
REMOTE_TUNNEL_TOKEN = "0.0.0.0:18010:127.0.0.1:8010"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def process_rows() -> list[tuple[int, int, str]]:
    proc = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,args="],
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    rows: list[tuple[int, int, str]] = []
    for line in proc.stdout.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) == 3:
            rows.append((int(fields[0]), int(fields[1]), fields[2]))
    return rows


def matching(pattern: str, *, parent_one: bool = False) -> list[int]:
    return [
        pid
        for pid, ppid, command in process_rows()
        if pattern in command
        and "official_baseline_watchdog_20260725.py" not in command
        and (not parent_one or ppid == 1)
    ]


def api_ok(url: str) -> bool:
    request = urllib.request.Request(url + "/models", headers={"Authorization": "Bearer token-mica"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=8) as response:
            return response.status == 200
    except Exception:
        return False


def terminal_count(root: Path) -> int:
    ids: set[str] = set()
    for status_path in root.glob("*/status.json"):
        try:
            row = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if row.get("status") in {"resolved", "unresolved"} and isinstance(row.get("instance_id"), str):
            ids.add(row["instance_id"])
    return len(ids)


def detached(command: list[str], log_path: Path, env: dict[str, str] | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    return proc.pid


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
    env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    env["NO_PROXY"] = "localhost,127.0.0.1"
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(key, None)
    return env


def ensure_remote_tunnel() -> int | None:
    if matching(REMOTE_TUNNEL_TOKEN):
        return None
    return detached(
        [
            "ssh",
            "-N",
            "-L",
            REMOTE_TUNNEL_TOKEN,
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            "5102",
            "jiayue_pu@183.174.228.159",
        ],
        LOG_DIR / "ssh_tunnel_159_8010.log",
        clean_env(),
    )


def ensure_remote_vllm() -> bool:
    remote_command = (
        "pgrep -f 'vllm.entrypoints.openai.api_server.*--port 8010' >/dev/null || "
        "(cd /new_disk/jiayue_pu/MICA && "
        "nohup bash mica_project/scripts/start_qwen36_vllm_159.sh "
        "> mica_project/logs/qwen36_vllm_159_8010_20260725.log 2>&1 </dev/null &)"
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-p",
            "5102",
            "jiayue_pu@183.174.228.159",
            remote_command,
        ],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0


def cleanup_finished_agent_containers() -> list[str]:
    active_tokens: set[str] = set()
    for _, _, command in process_rows():
        if "benchmarks.swebench.run_infer" not in command:
            continue
        match = re.search(r"--select\s+(\S+)", command)
        if not match:
            continue
        try:
            instance_id = Path(match.group(1)).read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        active_tokens.add(instance_id.replace("__", "_1776_"))

    env = clean_env()
    proc = subprocess.run(
        ["docker", "ps", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}"],
        text=True,
        capture_output=True,
        timeout=30,
        env=env,
        check=False,
    )
    stopped: list[str] = []
    for line in proc.stdout.splitlines():
        fields = line.split("\t", 2)
        if len(fields) != 3:
            continue
        container_id, name, image = fields
        if not name.startswith("agent-server-"):
            continue
        if any(token in image for token in active_tokens):
            continue
        try:
            stop = subprocess.run(
                ["docker", "stop", "-t", "10", container_id],
                text=True,
                capture_output=True,
                timeout=30,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # A wedged container must not terminate the hourly monitor. Leave
            # it for the next cleanup pass and continue checking active jobs.
            continue
        if stop.returncode == 0:
            stopped.append(f"{container_id}:{image}")
    return stopped


def archive_stale_lite_locks() -> list[str]:
    archived: list[str] = []
    for lock_dir in LITE_LOCK_DIR.glob("*.lock"):
        meta_path = lock_dir / "meta.txt"
        try:
            metadata = dict(
                line.split("=", 1)
                for line in meta_path.read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            pid = int(metadata["pid"])
        except (OSError, KeyError, ValueError):
            continue
        try:
            os.kill(pid, 0)
            continue
        except ProcessLookupError:
            pass
        except PermissionError:
            continue
        destination = lock_dir.with_name(
            f"{lock_dir.name}.stale_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        lock_dir.rename(destination)
        archived.append(f"{lock_dir.name}:pid={pid}")
    return archived


def check_once(autostart: bool = True) -> dict[str, object]:
    tunnel_pid = ensure_remote_tunnel() if autostart else None
    if tunnel_pid is not None:
        time.sleep(1)
    local_8010 = api_ok("http://127.0.0.1:8010/v1")
    local_8014 = api_ok("http://127.0.0.1:8014/v1")
    remote_159 = api_ok("http://127.0.0.1:18010/v1")
    lite_workers = matching("run_official_299_generation_recovery_chunks_20260720.sh", parent_one=True)
    verified_workers = matching("run_official_verified_test_recovery_20260725.py")
    process_commands = {pid: command for pid, _, command in process_rows()}
    verified_local_workers = [
        pid for pid in verified_workers if "qwen36_local_mica_docker.json" in process_commands.get(pid, "")
    ]
    verified_remote_workers = [
        pid for pid in verified_workers if "qwen36_159_mica_direct.json" in process_commands.get(pid, "")
    ]
    lite_evaluators = [
        pid
        for pid, _, command in process_rows()
        if "incremental_eval_completed_cases.py" in command and "SWE-bench_Verified" not in command
    ]
    verified_evaluators = [
        pid
        for pid, _, command in process_rows()
        if "incremental_eval_completed_cases.py" in command and "SWE-bench_Verified" in command
    ]
    actions: list[str] = []
    if tunnel_pid is not None:
        actions.append(f"started 159 API SSH tunnel pid={tunnel_pid}")
    env = clean_env()
    if autostart:
        if not remote_159 and ensure_remote_vllm():
            actions.append("requested restart of 159 Qwen3.6 vLLM service")
        for lock in archive_stale_lite_locks():
            actions.append(f"archived stale Lite lock {lock}")
        for container in cleanup_finished_agent_containers():
            actions.append(f"stopped finished agent container {container}")

    if autostart and local_8014 and not lite_workers and terminal_count(LITE_EVAL) < 300:
        worker_env = env.copy()
        worker_env.update(
            {
                "WORKER_ID": f"gpu45_official_lite_watchdog_{int(time.time())}",
                "LLM_CONFIG": ".llm_config/qwen36_local_mica_docker_8012.json",
                "MAX_ITERATIONS_BASE": "500",
                "MAX_ITERATIONS_STEP": "200",
            }
        )
        pid = detached(
            ["bash", str(LITE_SCRIPT)],
            LOG_DIR / "lite_gpu45_watchdog.log",
            worker_env,
        )
        actions.append(f"started Lite official worker pid={pid} endpoint=8012")
        lite_workers.append(pid)

    if (
        autostart
        and local_8010
        and len(lite_workers) < 2
        and terminal_count(LITE_EVAL) < 300
        and terminal_count(VERIFIED_EVAL) >= 150
    ):
        worker_env = env.copy()
        worker_env.update(
            {
                "WORKER_ID": f"gpu01_official_lite_watchdog_{int(time.time())}",
                "LLM_CONFIG": ".llm_config/qwen36_local_mica_docker.json",
                "MAX_ITERATIONS_BASE": "500",
                "MAX_ITERATIONS_STEP": "200",
            }
        )
        pid = detached(
            ["bash", str(LITE_SCRIPT)],
            LOG_DIR / "lite_gpu01_watchdog.log",
            worker_env,
        )
        actions.append(f"started second Lite official worker pid={pid} endpoint=8010")
        lite_workers.append(pid)

    if autostart and local_8010 and not verified_local_workers and terminal_count(VERIFIED_EVAL) < 150:
        verified_env = env.copy()
        verified_env["CONVERSATION_TIMEOUT"] = "10800"
        pid = detached(
            [
                "python",
                str(VERIFIED_SCRIPT),
                "--select",
                str(VERIFIED_LOCAL_SELECT),
                "--llm-config",
                ".llm_config/qwen36_local_mica_docker.json",
            ],
            LOG_DIR / "verified_local_8010_shard_watchdog.log",
            verified_env,
        )
        actions.append(f"started Verified local shard worker pid={pid} endpoint=local:8010")
        verified_workers.append(pid)
        verified_local_workers.append(pid)

    if autostart and remote_159 and not verified_remote_workers and terminal_count(VERIFIED_EVAL) < 150:
        verified_env = env.copy()
        verified_env["CONVERSATION_TIMEOUT"] = "10800"
        pid = detached(
            [
                "python",
                str(VERIFIED_SCRIPT),
                "--select",
                str(VERIFIED_REMOTE_SELECT),
                "--llm-config",
                ".llm_config/qwen36_159_mica_direct.json",
            ],
            LOG_DIR / "verified_159_vllm_watchdog.log",
            verified_env,
        )
        actions.append(f"started Verified official worker pid={pid} endpoint=159-vllm:8010")
        verified_workers.append(pid)
        verified_remote_workers.append(pid)

    if autostart and not lite_evaluators and terminal_count(LITE_EVAL) < 300:
        pid = detached(
            ["python", str(EVAL_SCRIPT), "--poll-seconds", "60"],
            LOG_DIR / "lite_eval_watchdog.log",
            env,
        )
        actions.append(f"started Lite official evaluator pid={pid}")
        lite_evaluators.append(pid)

    if autostart and not verified_evaluators and terminal_count(VERIFIED_EVAL) < 150:
        pid = detached(
            [
                "python",
                str(EVAL_SCRIPT),
                "--dataset",
                "princeton-nlp/SWE-bench_Verified",
                "--split",
                "test",
                "--select",
                str(VERIFIED_SELECT),
                "--generation-root",
                str(VERIFIED_OUTPUT),
                "--eval-root",
                str(VERIFIED_EVAL),
                "--poll-seconds",
                "60",
            ],
            LOG_DIR / "verified_eval_watchdog.log",
            env,
        )
        actions.append(f"started Verified official evaluator pid={pid}")
        verified_evaluators.append(pid)

    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    ).stdout.splitlines()
    return {
        "time": now(),
        "api": {"local_8010": local_8010, "local_8014": local_8014, "remote_159": remote_159},
        "process": {
            "lite_workers": lite_workers,
            "verified_workers": verified_workers,
            "verified_local_workers": verified_local_workers,
            "verified_remote_workers": verified_remote_workers,
            "lite_evaluators": lite_evaluators,
            "verified_evaluators": verified_evaluators,
        },
        "official_terminal": {
            "lite": terminal_count(LITE_EVAL),
            "verified": terminal_count(VERIFIED_EVAL),
        },
        "gpu": gpu,
        "actions": actions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=3600)
    parser.add_argument("--no-autostart", action="store_true")
    args = parser.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        status = check_once(autostart=not args.no_autostart)
        line = json.dumps(status, ensure_ascii=False)
        print(line, flush=True)
        with (LOG_DIR / "status.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if not args.daemon:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
