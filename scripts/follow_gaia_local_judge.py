#!/usr/bin/env python3
"""Incrementally judge GAIA output files with a locally hosted vLLM model."""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import time
from pathlib import Path

from gaia_llm_judge import judge_one, read_rows


for proxy_var in (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
):
    os.environ.pop(proxy_var, None)
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", default=[], type=Path)
    parser.add_argument("--input-glob", action="append", default=[])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--select",
        type=Path,
        default=None,
        help="Optional frozen instance-id manifest; rows outside it are ignored.",
    )
    parser.add_argument("--pid", action="append", type=int, default=[])
    parser.add_argument("--base-url", action="append", default=[])
    parser.add_argument("--api-key", default="token-mica")
    parser.add_argument("--model", default="Qwen3.6-35B-A3B")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    base_urls = args.base_url or ["http://127.0.0.1:18010"]

    selected: set[str] | None = None
    if args.select is not None:
        selected = {
            line.strip()
            for line in args.select.read_text().splitlines()
            if line.strip()
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    while True:
        completed: set[str] = set()
        if args.output.exists():
            completed = {
                str(row.get("instance_id"))
                for row in read_rows(args.output)
                if row.get("instance_id")
            }
        pending_by_id: dict[str, dict] = {}
        input_paths = list(args.input)
        for pattern in args.input_glob:
            input_paths.extend(Path(value) for value in glob.glob(pattern, recursive=True))
        # Later output files supersede earlier attempts for the same case.
        existing_paths = [path for path in set(input_paths) if path.exists()]
        for path in sorted(existing_paths, key=lambda value: value.stat().st_mtime):
            if path.exists() and path.stat().st_size:
                for row in read_rows(path):
                    instance_id = str(row.get("instance_id") or "")
                    if (
                        instance_id
                        and instance_id not in completed
                        and (selected is None or instance_id in selected)
                    ):
                        pending_by_id[instance_id] = row

        ordered_pending = [pending_by_id[key] for key in sorted(pending_by_id)]
        with args.output.open("a", encoding="utf-8") as handle:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, args.workers)
            ) as pool:
                futures = {
                    pool.submit(
                        judge_one,
                        row,
                        base_urls[index % len(base_urls)],
                        args.api_key,
                        args.model,
                        300,
                    ): row
                    for index, row in enumerate(ordered_pending)
                }
                for future in concurrent.futures.as_completed(futures):
                    row = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        print(
                            json.dumps(
                                {
                                    "event": "judge_retry",
                                    "instance_id": row.get("instance_id"),
                                    "error": str(exc),
                                }
                            ),
                            flush=True,
                        )
                        continue
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(
                        json.dumps(
                            {
                                "event": "judged",
                                "instance_id": result["instance_id"],
                                "status": result["status"],
                            }
                        ),
                        flush=True,
                    )

        if args.pid and not any(alive(pid) for pid in args.pid):
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
