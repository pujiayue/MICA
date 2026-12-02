#!/usr/bin/env python3
"""Run an infrastructure-prone command with bounded persisted backoff."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


INFRA = (
    "timeout", "timed out", "connection reset", "connection refused", "docker daemon",
    "socket", "network", "temporary failure", "no space left", "i/o error", "502", "503", "504",
)
DETERMINISTIC = (
    "syntaxerror", "importerror", "modulenotfounderror", "invalid argument", "permission denied",
    "unauthorized", "forbidden", "authentication", "unknown option",
)


def classify(text: str) -> str:
    lowered = text.lower()
    if any(term in lowered for term in DETERMINISTIC):
        return "deterministic"
    if any(term in lowered for term in INFRA):
        return "infrastructure"
    return "unknown"


def write_state(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--base-cooldown", type=int, default=30)
    parser.add_argument("--max-cooldown", type=int, default=900)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command after --")
    state: dict[str, object] = {"command": command, "attempts": []}
    for attempt in range(1, args.attempts + 1):
        run = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = run.stdout or ""
        kind = "success" if run.returncode == 0 else classify(output)
        state["attempts"].append({
            "attempt": attempt,
            "time": datetime.now(timezone.utc).isoformat(),
            "exit_code": run.returncode,
            "classification": kind,
            "tail": output[-4000:],
        })
        write_state(args.state, state)
        print(output, end="")
        if run.returncode == 0:
            return 0
        if kind != "infrastructure" or attempt == args.attempts:
            return run.returncode or 1
        cooldown = min(args.max_cooldown, args.base_cooldown * 2 ** (attempt - 1))
        time.sleep(cooldown)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
