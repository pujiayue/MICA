#!/usr/bin/env python3
from __future__ import annotations

import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path("/tmp/xdg-run-1016")
DOCKER_HOST = "unix:///tmp/xdg-run-1016/docker.sock"


def docker_available(env: dict[str, str]) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def main() -> None:
    env = os.environ.copy()
    env["DOCKER_HOST"] = DOCKER_HOST
    env["XDG_RUNTIME_DIR"] = str(RUNTIME)
    env["DOCKER_BUILDKIT"] = "1"
    proxy = "http://10.0.2.2:17890"
    env["http_proxy"] = proxy
    env["https_proxy"] = proxy
    env["HTTP_PROXY"] = proxy
    env["HTTPS_PROXY"] = proxy
    env["all_proxy"] = "socks5://10.0.2.2:17890"
    env["ALL_PROXY"] = "socks5://10.0.2.2:17890"
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["no_proxy"] = "localhost,127.0.0.1"
    env["DOCKERD_ROOTLESS_ROOTLESSKIT_DISABLE_HOST_LOOPBACK"] = "false"

    proc = subprocess.run(
        ["pgrep", "-f", "state-dir=/tmp/xdg-run-1016/dockerd-rootless"],
        capture_output=True,
        text=True,
    )
    pids = [int(line) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    current = os.getpid()
    for pid in pids:
        if pid != current:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    time.sleep(5)
    for pid in pids:
        if pid != current:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for runtime_path in (
        RUNTIME / "docker",
        RUNTIME / "dockerd-rootless",
        RUNTIME / "runc",
        RUNTIME / "docker.sock",
        RUNTIME / "docker.pid",
    ):
        if runtime_path.exists():
            try:
                runtime_path.rename(runtime_path.with_name(f"{runtime_path.name}.stale.generation.{stamp}"))
            except OSError:
                pass

    RUNTIME.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "openhands_swebench_lite" / "runs" / "pipeline_logs" / "generation_recovery_20260720"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"restart_docker_{stamp}.log"
    cmd = [
        "setsid",
        "/new_disk4/jiayue_pu/bin/dockerd-rootless.sh",
        "--exec-opt",
        "native.cgroupdriver=cgroupfs",
    ]
    with log_path.open("w", encoding="utf-8") as out:
        subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    for _ in range(90):
        if docker_available(env):
            print(f"docker_ready log={log_path}")
            return
        time.sleep(2)
    raise SystemExit(f"docker_not_ready log={log_path}")


if __name__ == "__main__":
    main()
