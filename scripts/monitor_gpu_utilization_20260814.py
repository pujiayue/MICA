#!/usr/bin/env python3
"""Continuously sample the complete local + server-159 experiment scope.

The CSV is append-only and intentionally lives on newdisk1. Remote sampling
uses BatchMode SSH. A separate atomic health snapshot records whether server
159, both Qwen3.5 endpoints, both local SSH tunnels, and the frozen-test result
inventory were observed. Missing server-159 evidence makes the snapshot
explicitly incomplete; it is never silently treated as a local-only report.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


QUERY = (
    "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,"
    "memory.total,power.draw --format=csv,noheader,nounits"
)
DEFAULT_Q35_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
)
DEFAULT_PROTOCOL_ROOT = Path(
    "/new_disk4/jiayue_pu/MICA/mica_project/data/splits/"
    "frozen_four_dataset_protocol_20260816"
)


def run(command: list[str], timeout: int = 8) -> tuple[str, str]:
    env = os.environ.copy()
    for key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        env.pop(key, None)
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, env=env
        )
    except subprocess.TimeoutExpired:
        return "", f"timeout after {timeout}s"
    except OSError as exc:
        return "", str(exc)
    if result.returncode != 0:
        return "", (result.stderr or f"exit={result.returncode}").strip()
    return result.stdout, ""


def rows(host: str, ssh_port: int) -> tuple[list[list[str]], str]:
    if host == "local":
        output, error = run(QUERY.split())
    else:
        output, error = run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ConnectTimeout=5",
                "-p",
                str(ssh_port),
                host,
                QUERY,
            ]
        )
    parsed = [
        [field.strip() for field in line.split(",")]
        for line in output.splitlines()
        if line.strip()
    ]
    if not parsed and not error:
        error = "nvidia-smi returned no GPU rows"
    return parsed, error


def local_endpoint_ok(port: int, api_key: str) -> tuple[bool, str]:
    """Probe a local SSH tunnel without inheriting shell proxy variables."""
    request = Request(
        f"http://127.0.0.1:{port}/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
            return response.status == 200, ""
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def remote_endpoint_rows(
    host: str, ssh_port: int, api_key: str
) -> tuple[list[dict[str, object]], str]:
    command = f"""for port in 8010 8011; do
model_ok=0
curl -fsS --max-time 5 -H 'Authorization: Bearer {api_key}' \\
  http://127.0.0.1:${{port}}/v1/models >/dev/null && model_ok=1
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:${{port}}/metrics 2>/dev/null || true)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running/{{print $2; exit}}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting/{{print $2; exit}}')
printf '%s,%s,%s,%s\n' "$port" "$model_ok" "${{running:-unknown}}" "${{waiting:-unknown}}"
done"""
    output, error = run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=5",
            "-p",
            str(ssh_port),
            host,
            command,
        ],
        timeout=15,
    )
    parsed: list[dict[str, object]] = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        parsed.append(
            {
                "port": int(fields[0]),
                "model_api_ok": fields[1] == "1",
                "requests_running": fields[2],
                "requests_waiting": fields[3],
            }
        )
    if len(parsed) != 2 and not error:
        error = f"expected 2 endpoint rows, got {len(parsed)}"
    return parsed, error


def read_selected(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def q35_frozen_progress(root: Path, protocol: Path) -> dict[str, object]:
    result: dict[str, object] = {
        "result_root": str(root),
        "server": "159",
        "model": "Qwen3.5-9B",
        "datasets": {},
    }
    datasets: dict[str, object] = {}
    for dataset, select_name, eval_name in (
        ("swe_lite", "swe_lite_test150.txt", "lite_official"),
        ("swe_verified", "swe_verified_test150.txt", "verified_official"),
    ):
        selected = read_selected(protocol / select_name)
        statuses: dict[str, str] = {}
        for path in (root / "eval" / eval_name).glob("*/status.json"):
            try:
                row = json.loads(path.read_text(errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            task_id = str(
                row.get("instance_id") or path.parent.name.replace("--", "__")
            ).replace("--", "__")
            status = str(row.get("status") or "")
            if task_id in selected and status in {"resolved", "unresolved"}:
                statuses[task_id] = status
        datasets[dataset] = {
            "resolved": sum(value == "resolved" for value in statuses.values()),
            "unresolved": sum(value == "unresolved" for value in statuses.values()),
            "binary": len(statuses),
            "target": len(selected),
            "missing": len(selected - statuses.keys()),
        }

    selected = read_selected(protocol / "gaia_test35.txt")
    statuses = {}
    judge = root / "eval" / "gaia_judge" / "results.jsonl"
    if judge.is_file():
        for line in judge.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(
                row.get("instance_id") or row.get("task_id") or row.get("id") or ""
            )
            status = str(row.get("status") or "")
            if row.get("resolved") is True:
                status = "resolved"
            elif row.get("resolved") is False:
                status = "unresolved"
            if task_id in selected and status in {"resolved", "unresolved"}:
                statuses[task_id] = status
    datasets["gaia_validation"] = {
        "resolved": sum(value == "resolved" for value in statuses.values()),
        "unresolved": sum(value == "unresolved" for value in statuses.values()),
        "binary": len(statuses),
        "target": len(selected),
        "missing": len(selected - statuses.keys()),
    }
    result["datasets"] = datasets
    result["inventory_available"] = root.is_dir() and protocol.is_dir()
    return result


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--duration", type=int, default=0, help="seconds; 0 means forever")
    parser.add_argument("--remote", default="jiayue_pu@183.174.228.159")
    parser.add_argument("--remote-port", type=int, default=5102)
    parser.add_argument("--remote-api-key", default="token-mica")
    parser.add_argument("--q35-root", type=Path, default=DEFAULT_Q35_ROOT)
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
    parser.add_argument("--health-output", type=Path)
    parser.add_argument(
        "--remote-required",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mark every sample incomplete when server 159 evidence is absent.",
    )
    args = parser.parse_args()
    health_output = args.health_output or args.output.with_suffix(".health.json")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.output.exists() or args.output.stat().st_size == 0
    started = time.monotonic()
    with args.output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(
                [
                    "timestamp",
                    "host",
                    "gpu",
                    "name",
                    "util_pct",
                    "memory_mib",
                    "memory_total_mib",
                    "power_w",
                ]
            )
            handle.flush()
        while True:
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            local_rows, local_error = rows("local", args.remote_port)
            remote_rows, remote_error = rows(args.remote, args.remote_port)
            for host, sampled in (("local", local_rows), (args.remote, remote_rows)):
                for values in sampled:
                    if len(values) >= 6:
                        writer.writerow([stamp, host, *values[:6]])
            handle.flush()

            remote_endpoints, remote_endpoint_error = remote_endpoint_rows(
                args.remote, args.remote_port, args.remote_api_key
            )
            local_tunnels = []
            for port in (18010, 18011):
                ok, error = local_endpoint_ok(port, args.remote_api_key)
                local_tunnels.append(
                    {"port": port, "model_api_ok": ok, "error": error}
                )
            progress = q35_frozen_progress(args.q35_root, args.protocol_root)
            issues = []
            if not local_rows:
                issues.append(f"local_gpu_sample_missing: {local_error}")
            if args.remote_required and not remote_rows:
                issues.append(f"server159_gpu_sample_missing: {remote_error}")
            if args.remote_required and (
                remote_endpoint_error
                or len(remote_endpoints) != 2
                or not all(row["model_api_ok"] for row in remote_endpoints)
            ):
                issues.append(
                    "server159_qwen35_endpoints_incomplete: "
                    + (remote_endpoint_error or "one or more endpoints unhealthy")
                )
            if args.remote_required and not all(
                row["model_api_ok"] for row in local_tunnels
            ):
                issues.append("server159_local_tunnels_incomplete")
            if args.remote_required and not progress["inventory_available"]:
                issues.append("server159_qwen35_result_inventory_missing")
            health = {
                "schema_version": 1,
                "timestamp": stamp,
                "scope": ["local", "server159"],
                "complete_scope": not issues,
                "issues": issues,
                "local_gpu_rows": len(local_rows),
                "local_gpu_error": local_error,
                "server159_gpu_rows": len(remote_rows),
                "server159_gpu_error": remote_error,
                "server159_endpoints": remote_endpoints,
                "server159_endpoint_error": remote_endpoint_error,
                "server159_local_tunnels": local_tunnels,
                "server159_qwen35_frozen_test": progress,
                "policy": (
                    "A monitoring/result snapshot is incomplete when required "
                    "server-159 GPU, endpoint, tunnel, or result evidence is absent."
                ),
            }
            atomic_json(health_output, health)
            if issues:
                print(json.dumps(health, ensure_ascii=False), flush=True)
            if args.duration and time.monotonic() - started >= args.duration:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
