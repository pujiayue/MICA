#!/usr/bin/env python3
"""Restart the GPU4 Qwen4B lane after the shared-disk stall clears."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


CODE = Path("/new_disk4/jiayue_pu/MICA/code_ready")
DATA = Path("/new_disk1/jiayue_pu_data")
PIPE = DATA / "mica_new_verified_mini_matrix_20260920/qwen35_4b"
PY = Path("/new_disk4/jiayue_pu/MICA/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python")
VLLM = Path("/new_disk4/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/vllm")
MODEL = DATA / "models/Qwen/Qwen3.5-4B"
RUNTIME = Path("/var/tmp/jiayue_pu_mica_runtime/qwen35_4b_gpu4_20260921")


def io_avg10() -> float:
    for line in Path("/proc/pressure/io").read_text().splitlines():
        if line.startswith("some "):
            return float(dict(item.split("=") for item in line.split()[1:])["avg10"])
    return 100.0


def gpu_memory() -> int:
    result = subprocess.run(
        ["nvidia-smi", "-i", "4", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip().splitlines()[0])


def model_ready() -> bool:
    try:
        request = urllib.request.Request(
            "http://127.0.0.1:8026/v1/models",
            headers={"Authorization": "Bearer token-mica"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            return "Qwen3.5-4B" in {
                row["id"] for row in json.load(response)["data"]
            }
    except Exception:
        return False


def combined_probe_ready() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8012/health", timeout=3) as response:
            row = json.load(response)
        return row.get("mode") == "combined" and str(row.get("physical_gpu")) == "5"
    except Exception:
        return False


def main() -> None:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / "recovery.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stable = 0
        while stable < 3:
            if (PIPE / ".complete").exists():
                return
            ready = io_avg10() < 20.0 and gpu_memory() < 4096
            stable = stable + 1 if ready else 0
            time.sleep(10)
        if not combined_probe_ready():
            raise RuntimeError("GPU5 combined MI probe is not healthy")

        vllm_log = (RUNTIME / "vllm_gpu4_8026.log").open("a")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="4", PYTHONNOUSERSITE="1",
                   VLLM_USE_V1="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
        server = subprocess.Popen([
            str(VLLM), "serve", str(MODEL), "--host", "0.0.0.0",
            "--port", "8026", "--api-key", "token-mica",
            "--served-model-name", "Qwen3.5-4B", "--tensor-parallel-size", "1",
            "--max-model-len", "65536", "--max-num-seqs", "1",
            "--gpu-memory-utilization", "0.90", "--dtype", "bfloat16",
            "--enable-chunked-prefill", "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
        ], cwd=CODE, env=env, stdin=subprocess.DEVNULL, stdout=vllm_log,
           stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(90):
            if model_ready():
                break
            if server.poll() is not None:
                raise RuntimeError("GPU4 vLLM exited during restart")
            time.sleep(2)
        else:
            raise RuntimeError("GPU4 vLLM did not become ready")

        for lane in (8, 9):
            log = (RUNTIME / f"train_lane{lane}.log").open("a")
            expression = (
                "import scripts.qwen35_4b_verified_skills_l1_pipeline_20260920 as p; "
                f"p.train_worker({lane}, port_override=8026)"
            )
            subprocess.Popen([
                "flock", "-n", f"/tmp/qwen35_4b_verified_gpu4_worker_lane{lane}.lock",
                str(PY), "-u", "-c", expression,
            ], cwd=CODE, stdin=subprocess.DEVNULL, stdout=log,
               stderr=subprocess.STDOUT, start_new_session=True)


if __name__ == "__main__":
    main()
