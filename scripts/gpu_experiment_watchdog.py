#!/usr/bin/env python3
"""Monitor MICA inference resources and recover dead model services.

The watchdog is deliberately conservative: a model that is still loading is
not restarted just because utilization is zero.  Recovery requires repeated
zero-utilization samples plus an unhealthy API or a missing serving process.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/new_disk1/jiayue_pu_data/code_ready")
LOG_DIR = ROOT / "mica_project" / "logs" / "gpu_watchdog"
STATUS = LOG_DIR / "status.jsonl"
LOG = LOG_DIR / "watchdog.log"
INTERVAL = int(os.environ.get("MICA_WATCHDOG_INTERVAL", "3600"))
ZERO_LIMIT = int(os.environ.get("MICA_WATCHDOG_ZERO_SAMPLES", "3"))
REMOTE = "jiayue_pu@183.174.228.159"
REMOTE_PORT = "5102"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{now()}] {message}\n")


def local(cmd: list[str], timeout: int = 20) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1,183.174.228.159"
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def remote(command: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return local(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=10",
            "-p",
            REMOTE_PORT,
            REMOTE,
            command,
        ],
        timeout=timeout,
    )


def gpu_rows(remote_host: bool = False) -> list[dict[str, int]]:
    command = "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits"
    proc = remote(command) if remote_host else local(command.split())
    rows = []
    if proc.returncode != 0:
        return rows
    for line in proc.stdout.splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) != 3:
            continue
        try:
            rows.append({"index": int(fields[0]), "util": int(fields[1]), "memory": int(fields[2])})
        except ValueError:
            continue
    return rows


def api_ok(url: str, remote_host: bool = False) -> bool:
    command = f"curl -sS --max-time 8 -H 'Authorization: Bearer token-mica' {url}/models >/dev/null"
    proc = remote(command, timeout=15) if remote_host else local(["bash", "-lc", command], timeout=15)
    return proc.returncode == 0


def process_exists(pattern: str, remote_host: bool = False) -> bool:
    command = f"pgrep -af {pattern!r} | grep -v grep >/dev/null"
    proc = remote(command) if remote_host else local(["bash", "-lc", command])
    return proc.returncode == 0


def loading_recent(log_path: Path, minutes: int = 20) -> bool:
    if not log_path.exists():
        return False
    age = time.time() - log_path.stat().st_mtime
    if age > minutes * 60:
        return False
    text = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
    return "Loading safetensors checkpoint shards" in text or "Starting to load model" in text


def start_local_vllm(port: int, devices: str, log_path: Path) -> None:
    env = f"CUDA_VISIBLE_DEVICES={devices}"
    extra = " --disable-custom-all-reduce" if devices == "4,5" else ""
    command = (
        f"{env} nohup {ROOT}/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/vllm serve "
        f"{ROOT}/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/995ad96eacd98c81ed38be0c5b274b04031597b0 "
        f"--host 127.0.0.1 --port {port} --api-key token-mica --served-model-name Qwen3.6-35B-A3B "
        f"--tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 2 --gpu-memory-utilization 0.85 "
        f"--dtype bfloat16 --enable-auto-tool-choice --tool-call-parser qwen3_xml{extra} "
        f"> {log_path} 2>&1 &"
    )
    local(["bash", "-lc", command], timeout=10)


def restart_local(port: int, devices: str, log_path: Path) -> str:
    # Only called after the API is unhealthy and the service is not loading.
    local(["bash", "-lc", f"pkill -f 'vllm.*--port {port}' || true"], timeout=10)
    time.sleep(3)
    start_local_vllm(port, devices, log_path)
    return f"restarted local vLLM port={port} devices={devices}"


def restart_remote() -> str:
    command = (
        "pkill -f 'scripts/openai_transformers_server.py.*--port 8010' || true; sleep 2; "
        "cd /new_disk/jiayue_pu && "
        "nohup /new_disk/jiayue_pu/miniconda3/envs/mica/bin/python scripts/openai_transformers_server.py "
        "--model-path /new_disk/jiayue_pu/models/Qwen3.6-35B-A3B --served-model-name Qwen3.6-35B-A3B "
        "--api-key token-mica --host 0.0.0.0 --port 8010 --max-new-tokens 512 "
        "> /new_disk/jiayue_pu/logs/mica_qwen36_8010_watchdog.log 2>&1 </dev/null &"
    )
    remote(command, timeout=20)
    return "restarted remote 159 Qwen3.6 API port=8010"


def main() -> None:
    zero = {"local01": 0, "local45": 0, "remote159": 0}
    while True:
        actions: list[str] = []
        local_rows = gpu_rows()
        remote_rows = gpu_rows(remote_host=True)
        snapshots = {
            "local01": [r for r in local_rows if r["index"] in (0, 1)],
            "local45": [r for r in local_rows if r["index"] in (4, 5)],
            "remote159": remote_rows,
        }
        for name, rows in snapshots.items():
            zero[name] = zero[name] + 1 if rows and all(r["util"] == 0 for r in rows) else 0

        local01_api = api_ok("http://127.0.0.1:8010/v1")
        local45_api = api_ok("http://127.0.0.1:8014/v1")
        remote_api = api_ok("http://127.0.0.1:8010/v1", remote_host=True)
        services = {
            "local01": {"api": local01_api, "proc": process_exists("vllm.*--port 8010"), "loading": loading_recent(ROOT / "openhands_swebench_lite/runs/vllm_logs/qwen36_8010_baseline_clean_20260724.log")},
            "local45": {"api": local45_api, "proc": process_exists("vllm.*--port 8014"), "loading": loading_recent(ROOT / "mica_project/logs/vllm/qwen36_8014_baseline_clean_20260724.log")},
            "remote159": {"api": remote_api, "proc": process_exists("openai_transformers_server.py.*--port 8010", remote_host=True), "loading": False},
        }
        if zero["local01"] >= ZERO_LIMIT and not services["local01"]["api"] and not services["local01"]["loading"]:
            actions.append(restart_local(8010, "0,1", ROOT / "openhands_swebench_lite/runs/vllm_logs/qwen36_8010_watchdog.log"))
            zero["local01"] = 0
        if zero["local45"] >= ZERO_LIMIT and not services["local45"]["api"] and not services["local45"]["loading"]:
            actions.append(restart_local(8014, "4,5", ROOT / "mica_project/logs/vllm/qwen36_8014_watchdog.log"))
            zero["local45"] = 0
        if zero["remote159"] >= ZERO_LIMIT and not services["remote159"]["api"]:
            actions.append(restart_remote())
            zero["remote159"] = 0

        record = {
            "time": now(),
            "gpu": snapshots,
            "zero_samples": zero.copy(),
            "services": services,
            "actions": actions,
        }
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        write_log(json.dumps(record, ensure_ascii=False))
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
