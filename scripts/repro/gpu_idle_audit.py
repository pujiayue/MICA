#!/usr/bin/env python3
"""Record a wall-clock alert for loaded model services with no requests."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from paths import LOG_ROOT, RUNTIME_ROOT


def running_requests(endpoint: str) -> float | None:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(endpoint.rstrip("/").removesuffix("/v1") + "/metrics", timeout=5) as response:
            text = response.read().decode(errors="replace")
    except Exception:
        return None
    return sum(float(match.group(1)) for match in re.finditer(
        r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.MULTILINE
    ))


def process_exists(pattern: str) -> bool:
    run = subprocess.run(["ps", "-eo", "args="], text=True, capture_output=True, check=False)
    return re.search(pattern, run.stdout) is not None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    threshold = int(config.get("idle_seconds", 600))
    state_path = RUNTIME_ROOT / "state/gpu-idle-audit.json"
    log_path = LOG_ROOT / "gpu-idle-alerts.jsonl"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    now = int(time.time())
    alerts = []

    for allocation in config.get("allocations", []):
        name = str(allocation["name"])
        requests = running_requests(str(allocation["endpoint"]))
        expected = process_exists(str(allocation["expected_process_regex"]))
        row = state.setdefault(name, {})
        if requests == 0 and expected:
            row.setdefault("idle_since", now)
            idle_for = now - int(row["idle_since"])
        else:
            row.pop("idle_since", None)
            idle_for = 0
        if idle_for >= threshold and now - int(row.get("last_alert", 0)) >= threshold:
            alert = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "allocation": name,
                "endpoint": allocation["endpoint"],
                "gpu_ids": allocation.get("gpu_ids", []),
                "idle_seconds": idle_for,
                "running_requests": requests,
                "expected_process_present": expected,
            }
            alerts.append(alert)
            with log_path.open("a") as stream:
                stream.write(json.dumps(alert) + "\n")
            row["last_alert"] = now

    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({"status": "alert" if alerts else "ok", "alerts": alerts}, indent=2))
    return 2 if alerts else 0


if __name__ == "__main__":
    raise SystemExit(main())
