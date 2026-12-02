#!/usr/bin/env python3
"""Prepare local SWE-bench Verified task, image manifest, and queue files."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "mica_project" / "data"
HF_DIR = DATA_DIR / "hf" / "SWE-bench_Verified"
PARQUET = HF_DIR / "test-00000-of-00001.parquet"
PARQUET_URL = (
    "https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/"
    "resolve/main/data/test-00000-of-00001.parquet"
)
TASKS = DATA_DIR / "swebench_verified_tasks.json"
TASK_IDS = DATA_DIR / "swebench_verified_task_ids_500.json"
MANIFEST = DATA_DIR / "swebench_verified_image_manifest.tsv"
MISSING = DATA_DIR / "swebench_verified_missing_images.tsv"
RUNS = ROOT / "openhands_swebench_verified" / "runs"
QUEUE_DIR = RUNS / "queues"
QUEUE = QUEUE_DIR / "swebench_verified_500_queue.jsonl"
QUEUE_META = QUEUE_DIR / "swebench_verified_500_queue.meta.json"


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1"
    docker_host = env.get("DOCKER_HOST", "")
    docker_sock = docker_host.removeprefix("unix://") if docker_host.startswith("unix://") else ""
    if not docker_sock or not Path(docker_sock).exists():
        env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
        env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    return env


def docker_image_exists(image: str, env: dict[str, str]) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return proc.returncode == 0


def ensure_parquet() -> None:
    HF_DIR.mkdir(parents=True, exist_ok=True)
    if PARQUET.exists() and PARQUET.stat().st_size > 1000:
        return
    print(f"download: {PARQUET_URL}")
    urllib.request.urlretrieve(PARQUET_URL, PARQUET)


def official_image(instance_id: str) -> str:
    repo, name = instance_id.split("__", 1)
    return f"swebench/sweb.eval.x86_64.{repo}_1776_{name}:latest".lower()


def local_image(instance_id: str) -> str:
    repo, name = instance_id.split("__", 1)
    return f"sweb.eval.x86_64.{repo}__{name}:latest".lower()


def main() -> None:
    env = clean_env()
    ensure_parquet()
    df = pd.read_parquet(PARQUET)
    records = df.to_dict(orient="records")
    records.sort(key=lambda row: row["instance_id"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TASKS.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    TASK_IDS.write_text(
        json.dumps([row["instance_id"] for row in records], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    manifest_rows = []
    missing_rows = []
    for row in records:
        iid = row["instance_id"]
        remote = official_image(iid)
        local = local_image(iid)
        manifest_row = {
            "instance_id": iid,
            "remote_image": remote,
            "local_image": local,
            "tar_name": local.replace(":", "_") + ".tar.gz",
        }
        manifest_rows.append(manifest_row)
        if not (docker_image_exists(remote, env) or docker_image_exists(local, env)):
            missing_rows.append(manifest_row)

    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["instance_id", "remote_image", "local_image", "tar_name"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    with MISSING.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["instance_id", "remote_image", "local_image", "tar_name"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(missing_rows)

    missing_ids = {row["instance_id"] for row in missing_rows}
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    with QUEUE.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(records):
            iid = row["instance_id"]
            queue_row = {
                "queue_index": idx,
                "instance_id": iid,
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "problem_statement": row["problem_statement"],
                "eval_image_available": iid not in missing_ids,
                "local_eval_image": local_image(iid),
                "remote_eval_image": official_image(iid),
                "generation_status": "pending",
                "prediction_status": "pending",
            }
            f.write(json.dumps(queue_row, ensure_ascii=False) + "\n")

    QUEUE_META.write_text(
        json.dumps(
            {
                "timestamp": datetime.now().isoformat(),
                "dataset": "SWE-bench/SWE-bench_Verified",
                "split": "test",
                "parquet": str(PARQUET),
                "tasks": str(TASKS),
                "task_ids": str(TASK_IDS),
                "manifest": str(MANIFEST),
                "missing": str(MISSING),
                "queue": str(QUEUE),
                "task_count": len(records),
                "eval_images_available": len(records) - len(missing_rows),
                "eval_images_missing": len(missing_rows),
                "missing_instance_ids": [row["instance_id"] for row in missing_rows],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"tasks: {TASKS}")
    print(f"task ids: {TASK_IDS}")
    print(f"manifest: {MANIFEST}")
    print(f"missing: {MISSING}")
    print(f"queue: {QUEUE}")
    print(f"eval images available: {len(records) - len(missing_rows)}/{len(records)}")
    if missing_rows:
        print("first missing:")
        for row in missing_rows[:20]:
            print(f"  {row['instance_id']} -> {row['remote_image']}")


if __name__ == "__main__":
    main()
