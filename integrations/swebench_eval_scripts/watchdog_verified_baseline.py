#!/usr/bin/env python3
"""Hourly watchdog for the local Qwen3.6 SWE-bench Verified baseline run."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "openhands_swebench_verified" / "runs"
PIPELINE = ROOT / "openhands_swebench_lite" / "scripts" / "run_qwen36_verified_baseline_then_eval.sh"
START_QWEN = ROOT / "openhands_swebench_lite" / "scripts" / "start_qwen36_vllm.sh"


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
    env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    env["OPENHANDS_SWEBENCH_BENCHMARK"] = "verified"
    return env


def sh(cmd: list[str], timeout: int = 30, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            cwd=ROOT,
            env=env or clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return subprocess.CompletedProcess(cmd, 124, stdout, stderr + f"\ntimeout after {timeout}s")


def append(log: Path, message: str) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(message.rstrip() + "\n")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pid_from_file(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return int(text) if text else None
    except Exception:
        return None


def port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def qwen_ok(env: dict[str, str]) -> bool:
    proc = sh(
        [
            "curl",
            "-sS",
            "--max-time",
            "10",
            "-H",
            "Authorization: Bearer token-mica",
            "http://127.0.0.1:8010/v1/models",
        ],
        timeout=15,
        env=env,
    )
    return proc.returncode == 0 and "Qwen3.6-35B-A3B" in proc.stdout


def docker_ok(env: dict[str, str]) -> bool:
    proc = sh(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=20, env=env)
    return proc.returncode == 0


def restart_docker(run_dir: Path, log: Path, env: dict[str, str]) -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    restart_log = run_dir / f"watchdog_restart_docker_{stamp}.log"
    proc = subprocess.run(
        ["pgrep", "-f", "state-dir=/tmp/xdg-run-1016/dockerd-rootless"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    current = os.getpid()
    for line in proc.stdout.splitlines():
        if line.strip().isdigit():
            pid = int(line.strip())
            if pid != current:
                try:
                    os.kill(pid, 15)
                except ProcessLookupError:
                    pass
    time.sleep(5)
    for line in proc.stdout.splitlines():
        if line.strip().isdigit():
            pid = int(line.strip())
            if pid != current:
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass
    for runtime_path in (
        Path("/tmp/xdg-run-1016/docker"),
        Path("/tmp/xdg-run-1016/dockerd-rootless"),
        Path("/tmp/xdg-run-1016/runc"),
        Path("/tmp/xdg-run-1016/docker.sock"),
        Path("/tmp/xdg-run-1016/docker.pid"),
    ):
        if runtime_path.exists():
            try:
                runtime_path.rename(runtime_path.with_name(f"{runtime_path.name}.stale.{stamp}"))
            except OSError:
                pass
    cmd = [
        "setsid",
        "/new_disk4/jiayue_pu/bin/dockerd-rootless.sh",
        "--exec-opt",
        "native.cgroupdriver=cgroupfs",
    ]
    with restart_log.open("w", encoding="utf-8") as out:
        subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    time.sleep(20)
    append(log, f"action=restart_docker log={restart_log} docker_ok_after_restart={docker_ok(env)}")


def stage(run_dir: Path) -> str:
    text = read_text(run_dir / "pipeline.log")
    if "finished_at=" in text:
        return "finished"
    for name in ("export_success_failure", "swebench_evaluation", "qwen36_generation", "prebuild_runtime_images"):
        if f"[stage] {name}" in text:
            return name
    return "starting"


def runtime_counts() -> dict[str, int]:
    path = RUNS / "runtime_images" / "openhands_runtime_images.jsonl"
    rows: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[str(row.get("instance_id"))] = str(row.get("status"))
    counts: dict[str, int] = {}
    for status in rows.values():
        counts[status] = counts.get(status, 0) + 1
    counts["unique"] = len(rows)
    return counts


def prediction_count(run_id: str) -> int:
    path = RUNS / "predictions" / f"qwen36_openhands_verified_{run_id}.jsonl"
    if not path.exists():
        return 0
    seen = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("generation_status") == "completed":
            seen.add(row.get("instance_id"))
    return len(seen)


def latest_existing(paths: list[Path]) -> Path:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return paths[0]
    return max(existing, key=lambda path: path.stat().st_mtime)


def restart_pipeline(run_id: str, run_dir: Path, log: Path, reason: str, env: dict[str, str]) -> None:
    restart_log = run_dir / f"watchdog_restart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    cmd = [
        "setsid",
        "env",
        f"RUN_ID={run_id}",
        "OPENHANDS_SWEBENCH_BENCHMARK=verified",
        "MAX_ITERATIONS=100",
        "EVAL_WORKERS=4",
        "PREBUILD_RETRIES=2",
        "BUILD_TIMEOUT=3600",
        "bash",
        str(PIPELINE),
    ]
    with restart_log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    (run_dir / "pipeline.pid").write_text(str(proc.pid), encoding="utf-8")
    append(log, f"action=restart_pipeline reason={reason} new_pid={proc.pid} restart_log={restart_log}")


def maybe_start_qwen(run_dir: Path, log: Path, env: dict[str, str]) -> None:
    if qwen_ok(env):
        return
    if port_open("127.0.0.1", 8010):
        append(log, "warning=qwen_port_open_but_api_unhealthy action=not_killing_existing_process")
        return
    if START_QWEN.exists():
        qlog = run_dir / f"watchdog_start_qwen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        with qlog.open("w", encoding="utf-8") as out:
            subprocess.Popen(["bash", str(START_QWEN)], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        append(log, f"action=start_qwen script={START_QWEN} log={qlog}")
    else:
        append(log, f"warning=qwen_api_down start_script_missing={START_QWEN}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stale-minutes", type=int, default=90)
    args = parser.parse_args()

    env = clean_env()
    run_id = args.run_id
    run_dir = RUNS / "pipeline_logs" / run_id
    log = run_dir / "watchdog.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now().isoformat()
    current_stage = stage(run_dir)
    pid = pid_from_file(run_dir / "pipeline.pid")
    alive = bool(pid and pid_alive(pid))
    counts = runtime_counts()
    preds = prediction_count(run_id)
    docker = docker_ok(env)
    qwen = qwen_ok(env)
    prebuild_candidates = [run_dir / "prebuild.log"]
    prebuild_candidates.extend(run_dir.glob("prebuild_*.log"))
    prebuild = latest_existing(prebuild_candidates)
    generation = run_dir / "generation.log"
    active_log = generation if current_stage == "qwen36_generation" else prebuild
    active_mtime = active_log.stat().st_mtime if active_log.exists() else 0
    stale_seconds = time.time() - active_mtime if active_mtime else 0

    append(
        log,
        (
            f"===== watchdog_at={now} run_id={run_id} stage={current_stage} "
            f"pid={pid} alive={alive} docker_ok={docker} qwen_ok={qwen} "
            f"runtime_counts={counts} completed_predictions={preds} "
            f"active_log={active_log} stale_minutes={stale_seconds / 60:.1f}"
        ),
    )

    if not docker:
        append(log, "warning=docker_unavailable action=restart_docker")
        restart_docker(run_dir, log, env)
        docker = docker_ok(env)
        if not docker:
            append(log, "error=docker_still_unavailable action=stop_this_watchdog_cycle")
            return 2

    maybe_start_qwen(run_dir, log, env)

    if current_stage == "finished":
        append(log, "status=finished action=none")
        return 0

    if not alive:
        restart_pipeline(run_id, run_dir, log, "pipeline_pid_not_alive", env)
        return 0

    worker = sh(
        [
            "pgrep",
            "-af",
            "prebuild_openhands_runtime_images.py|runtime_build|run_qwen36_officialdocker_queue.sh|run_generation_instance.py|swebench.harness.run_evaluation",
        ],
        timeout=20,
        env=env,
    )
    if worker.returncode != 0 and stale_seconds > args.stale_minutes * 60:
        restart_pipeline(run_id, run_dir, log, "alive_but_no_worker_and_stale", env)
        return 0

    append(log, "status=ok action=none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
