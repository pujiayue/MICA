#!/usr/bin/env python3
"""Audit local OpenHands + SWE-bench Lite Docker prerequisites."""

from __future__ import annotations

import csv
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "openhands_swebench_lite" / "runs" / "audits"
MANIFEST = ROOT / "mica_project" / "data" / "swebench_lite_image_manifest.tsv"
TASK_IDS = ROOT / "mica_project" / "data" / "swebench_lite_task_ids_300.json"
OPENHANDS_ROOT = ROOT / "agent_safety" / "OpenHands"
OPENHANDS_PYTHON = OPENHANDS_ROOT / ".venv" / "bin" / "python"


def run(cmd: list[str], env: dict[str, str] | None = None) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30, env=env)
        return {"ok": p.returncode == 0, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def image_exists(image: str, env: dict[str, str]) -> bool:
    return run(["docker", "image", "inspect", image], env=env)["ok"]


def module_status(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
        return {"ok": True, "file": getattr(mod, "__file__", None)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    docker_host = os.environ.get("DOCKER_HOST", "")
    docker_sock = docker_host.removeprefix("unix://") if docker_host.startswith("unix://") else ""
    if not docker_sock or not Path(docker_sock).exists():
        os.environ["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
        os.environ["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    else:
        os.environ.setdefault("XDG_RUNTIME_DIR", str(Path(docker_sock).parent))
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"

    env = os.environ.copy()
    rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    task_ids = json.loads(TASK_IDS.read_text())
    available = []
    missing = []
    for row in rows:
        if image_exists(row["local_image"], env) or image_exists(row["remote_image"], env):
            available.append(row["instance_id"])
        else:
            missing.append(row)

    docker_info = run(["docker", "info", "--format", "{{json .}}"], env=env)
    agent_image = image_exists("ghcr.io/openhands/agent-server:latest-python", env)

    py = {
        "python": sys.executable,
        "swebench": module_status("swebench"),
        "swebench_run_evaluation": module_status("swebench.harness.run_evaluation"),
        "openhands_sdk": module_status("openhands.sdk"),
    }

    if OPENHANDS_PYTHON.exists():
        full_openhands = run(
            [
                str(OPENHANDS_PYTHON),
                "-c",
                "import openhands.core.main, openhands.agenthub.codeact_agent; print('ok')",
            ],
            env=env,
        )
    else:
        full_env = env.copy()
        full_env["PYTHONPATH"] = str(OPENHANDS_ROOT)
        full_openhands = run(
            [
                sys.executable,
                "-c",
                "import openhands.core.main, openhands.agenthub.codeact_agent; print('ok')",
            ],
            env=full_env,
        )

    report = {
        "timestamp": datetime.now().isoformat(),
        "docker_host": env.get("DOCKER_HOST"),
        "xdg_runtime_dir": env.get("XDG_RUNTIME_DIR"),
        "task_count": len(task_ids),
        "manifest_count": len(rows),
        "eval_images_available": len(available),
        "eval_images_missing": len(missing),
        "missing_images": missing,
        "openhands_agent_server_image": agent_image,
        "docker_info_ok": docker_info["ok"],
        "python": py,
        "openhands_python": str(OPENHANDS_PYTHON),
        "full_openhands_codeact_import": full_openhands,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"tasks: {len(task_ids)}")
    print(f"eval images available: {len(available)}/{len(rows)}")
    print(f"missing eval images: {len(missing)}")
    for row in missing:
        print(f"  missing: {row['instance_id']} -> {row['local_image']}")
    print(f"openhands agent-server image: {agent_image}")
    print(f"swebench harness import: {py['swebench_run_evaluation']['ok']}")
    print(f"full OpenHands CodeAct import: {full_openhands['ok']}")
    if not full_openhands["ok"]:
        print(f"  reason: {(full_openhands.get('stderr') or full_openhands.get('stdout') or full_openhands.get('error', '')).strip()[:300]}")
    print(f"audit: {out}")


if __name__ == "__main__":
    main()
