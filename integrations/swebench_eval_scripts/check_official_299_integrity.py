#!/usr/bin/env python3
"""Check MICA 299-case official SWE-bench Lite baseline integrity."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SELECT = ROOT / "openhands_swebench_lite/config/swebench_lite_test_299_exclude_missing_sphinx8627.txt"
META = SELECT.with_suffix(".meta.json")
BASELINE = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299"
OFFICIAL = ROOT / "official_benchmarks/sources/openhands-benchmarks"
DOCKER_ENV = {
    "DOCKER_HOST": "unix:///tmp/xdg-run-1016-sdk/docker.sock",
    "XDG_RUNTIME_DIR": "/tmp/xdg-run-1016-sdk",
}


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 60) -> str:
    env = os.environ.copy()
    env.update(DOCKER_ENV)
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(key, None)
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
    return (proc.stdout + proc.stderr).strip()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def latest_output_dir() -> Path | None:
    outputs = sorted(BASELINE.rglob("output.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return outputs[0].parent if outputs else None


def jsonl_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        iid = row.get("instance_id")
        if isinstance(iid, str):
            ids.add(iid)
    return ids


def docker_images() -> set[str]:
    out = run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=120)
    return set(out.splitlines())


def official_eval_image(instance_id: str) -> str:
    repo, name = instance_id.split("__", 1)
    return f"swebench/sweb.eval.x86_64.{repo}_1776_{name}:latest".lower()


def main() -> int:
    selected = read_ids(SELECT)
    selected_set = set(selected)
    meta = json.loads(META.read_text()) if META.exists() else {}
    excluded = set(meta.get("excluded", []))
    images = docker_images()

    eval_expected = {official_eval_image(iid): iid for iid in selected}
    eval_present = {image for image in eval_expected if image in images}
    missing_eval = [eval_expected[image] for image in sorted(set(eval_expected) - eval_present)]

    agent_images = [image for image in images if image.startswith("ghcr.io/openhands/eval-agent-server:")]
    selected_agent_hits = []
    for iid in selected:
        repo, name = iid.split("__", 1)
        tag_piece = f"sweb.eval.x86_64.{repo}_1776_{name}".lower()
        if any(tag_piece in image for image in agent_images):
            selected_agent_hits.append(iid)

    out_dir = latest_output_dir()
    generated_ids: set[str] = set()
    error_ids: set[str] = set()
    report_ids: set[str] = set()
    if out_dir:
        generated_ids = jsonl_ids(out_dir / "output.jsonl")
        error_ids = jsonl_ids(out_dir / "output_errors.jsonl")
        report = out_dir / "output.report.json"
        if report.exists():
            data = json.loads(report.read_text(encoding="utf-8", errors="replace"))
            for key in ("resolved_ids", "unresolved_ids", "error_ids"):
                vals = data.get(key, [])
                if isinstance(vals, list):
                    report_ids.update(x for x in vals if isinstance(x, str))

    print("===== official_299_integrity =====")
    print(f"select_file={SELECT}")
    print(f"official_total={meta.get('official_total')} selected_total={len(selected)} excluded={sorted(excluded)}")
    print(f"select_unique={len(selected_set)} duplicate_count={len(selected) - len(selected_set)}")
    print(f"excluded_in_select={sorted(selected_set & excluded)}")
    print(f"eval_images_present={len(eval_present)}/{len(selected)} missing_eval_count={len(missing_eval)}")
    if missing_eval:
        print("missing_eval_first20=" + ",".join(missing_eval[:20]))
    print(f"agent_images_for_selected_present={len(set(selected_agent_hits))}/{len(selected)}")
    print(f"latest_output_dir={out_dir or 'pending'}")
    if out_dir:
        output_seen = generated_ids | error_ids
        print(f"generated_output_ids={len(generated_ids)} error_ids={len(error_ids)} output_or_error_coverage={len(output_seen)}/{len(selected)}")
        print(f"unexpected_generated_ids={sorted((generated_ids | error_ids) - selected_set)[:20]}")
        print(f"selected_missing_from_output_or_error_first20={sorted(selected_set - output_seen)[:20]}")
        if report_ids:
            print(f"eval_report_ids={len(report_ids)} unexpected_report_ids={sorted(report_ids - selected_set)[:20]}")
            print(f"selected_missing_from_report_first20={sorted(selected_set - report_ids)[:20]}")
    print("status=usable_after_official_eval_if unexpected sets are empty and report covers generated predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
