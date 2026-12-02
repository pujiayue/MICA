#!/usr/bin/env python3
"""Monitor official OpenHands SWE-bench runs.

This is intentionally read-only. It treats only entries in official
``output.jsonl`` as generated predictions, and treats ``output_errors.jsonl``
as failed generation attempts. Task success rate is reported only from the
official SWE-bench evaluation report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "openhands_swebench_lite" / "runs" / "official_qwen36_baseline"
SDK_DOCKER_HOST = "unix:///tmp/xdg-run-1016-sdk/docker.sock"
SDK_XDG_RUNTIME_DIR = "/tmp/xdg-run-1016-sdk"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"_invalid_json": line[:200]})
    return rows


def sh(cmd: list[str], timeout: int = 30) -> str:
    env = os.environ.copy()
    env["DOCKER_HOST"] = SDK_DOCKER_HOST
    env["XDG_RUNTIME_DIR"] = SDK_XDG_RUNTIME_DIR
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(key, None)
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:
        return f"ERROR running {' '.join(cmd)}: {exc}"
    out = (proc.stdout + proc.stderr).strip()
    return out if out else f"rc={proc.returncode}"


def pct(num: int, den: int) -> str:
    return "n/a" if den <= 0 else f"{num / den * 100:.2f}% ({num}/{den})"


def latest_run(base: Path) -> Path | None:
    candidates = sorted(
        (p for p in base.rglob("output.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0].parent if candidates else None


def patch_text(row: dict[str, Any]) -> str:
    for key in ("model_patch", "patch", "git_patch", "diff"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    test_result = row.get("test_result")
    if isinstance(test_result, dict):
        value = test_result.get("git_patch") or test_result.get("model_patch")
        if isinstance(value, str):
            return value
    return ""


def classify_errors(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "max_iteration": 0,
        "context_window": 0,
        "connection": 0,
        "docker_or_image": 0,
        "other": 0,
    }
    for row in rows:
        text = json.dumps(row, ensure_ascii=False)
        low = text.lower()
        if "maxiterationsreached" in low or "maximum iterations" in low:
            counts["max_iteration"] += 1
        elif "contextwindow" in low or "context window" in low:
            counts["context_window"] += 1
        elif "connection refused" in low or "server disconnected" in low or "timed out" in low:
            counts["connection"] += 1
        elif "docker" in low or "image" in low or "container" in low:
            counts["docker_or_image"] += 1
        else:
            counts["other"] += 1
    return counts


def load_report(run_dir: Path) -> dict[str, Any] | None:
    for path in (run_dir / "output.report.json", *sorted(run_dir.glob("*.report.json"))):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                return {"_invalid_report": str(path)}
    return None


def summarize(run_dir: Path, expected: int) -> str:
    output = run_dir / "output.jsonl"
    errors = run_dir / "output_errors.jsonl"
    critic = run_dir / "output.critic_attempt_1.jsonl"
    out_rows = read_jsonl(output)
    err_rows = read_jsonl(errors)
    patches = [patch_text(row) for row in out_rows]
    nonempty = sum(1 for patch in patches if patch.strip())
    zero_patch = len(out_rows) - nonempty
    error_counts = classify_errors(err_rows)

    lines = [
        f"===== official_monitor_at={datetime.now().isoformat()} =====",
        f"run_dir={run_dir}",
        f"output_jsonl={output} rows={len(out_rows)}",
        f"output_errors_jsonl={errors} rows={len(err_rows)}",
        f"critic_jsonl={critic} rows={len(read_jsonl(critic))}",
        f"generation_coverage={pct(len(out_rows), expected)}",
        f"generation_nonempty_patch_rate={pct(nonempty, len(out_rows))}",
        f"generation_zero_patch={zero_patch}",
        f"generation_error_counts={error_counts}",
    ]

    report = load_report(run_dir)
    if report is None:
        lines.append("task_success_rate=pending_until_official_swebench_eval")
    else:
        resolved_ids = report.get("resolved_ids") or report.get("resolved") or []
        unresolved_ids = report.get("unresolved_ids") or report.get("unresolved") or []
        if isinstance(resolved_ids, int):
            resolved = resolved_ids
            total = int(report.get("total", resolved + int(unresolved_ids or 0)))
        else:
            resolved = len(resolved_ids)
            total = resolved + (len(unresolved_ids) if isinstance(unresolved_ids, list) else 0)
            total = int(report.get("total", report.get("total_instances", total)))
        lines.append(f"task_success_rate={pct(resolved, total)}")
        lines.append("official_report=" + json.dumps(report, ensure_ascii=False, sort_keys=True)[:4000])

    lines.extend(
        [
            "tmux:",
            sh(["tmux", "ls"], timeout=10),
            "sdk_docker_ps:",
            sh(["docker", "ps", "--format", "table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Image}}"]),
            "sdk_swebench_images_loaded:",
            sh(["bash", "-lc", "docker images --format '{{.Repository}}:{{.Tag}}' | grep '^swebench/sweb\\.eval' | wc -l"]),
            "disk:",
            sh(["df", "-h", "/new_disk4/jiayue_pu"], timeout=10),
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--expected", type=int, default=300)
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run(args.base)
    if run_dir is None:
        print(f"No official run found under {args.base}")
        return 1
    print(summarize(run_dir, args.expected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
