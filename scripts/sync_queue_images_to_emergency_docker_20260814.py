#!/usr/bin/env python3
"""Stream queue runtime images from the old dataset daemon to emergency Docker.

The transfer is deliberately image-by-image: shared layers are deduplicated by
Docker, no temporary tar archive is written, and interruption is recoverable.
Queue order is preserved so active experiments receive their next images first.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys


def docker(host: str, *args: str, **kwargs) -> subprocess.CompletedProcess[str]:
    env = {**__import__("os").environ, "DOCKER_HOST": host}
    return subprocess.run(["docker", *args], env=env, text=True, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("queues", nargs="+", type=pathlib.Path)
    parser.add_argument("--source", default="unix:///tmp/xdg-run-1016-datasets/docker.sock")
    parser.add_argument("--target", default="unix:///tmp/xdg-run-1016-mica-sda/docker.sock")
    parser.add_argument("--limit", type=int, default=0, help="0 means all queued cases")
    parser.add_argument("--image-kind", choices=("runtime", "base", "both"), default="runtime")
    parser.add_argument("--target-data-root", type=pathlib.Path,
                        default=pathlib.Path("/var/tmp/jiayue_pu_mica_docker_sda/docker-data"))
    parser.add_argument("--min-free-gib", type=float, default=500.0)
    args = parser.parse_args()

    listed = docker(args.source, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}", capture_output=True)
    if listed.returncode:
        sys.stderr.write(listed.stderr)
        return listed.returncode
    tags = [line.strip() for line in listed.stdout.splitlines() if line.strip()]

    case_ids: list[str] = []
    seen: set[str] = set()
    # Round-robin gives all six active queues a warm prefix rather than making
    # the last queue wait for hundreds of images from the first queue.
    rows = [
        [line.strip() for line in path.read_text().splitlines() if line.strip()]
        for path in args.queues
    ]
    for index in range(max(map(len, rows), default=0)):
        for row in rows:
            if index < len(row) and row[index] not in seen:
                seen.add(row[index])
                case_ids.append(row[index])

    selected: list[str] = []
    for case_id in case_ids:
        tail = case_id.split("__", 1)[-1].lower()
        runtime_matches = [
            tag for tag in tags if tail in tag.lower() and tag.endswith("-source-minimal")
        ]
        base_matches = [
            tag for tag in tags
            if tail in tag.lower()
            and "sweb.eval" in tag.lower()
            and "eval-agent-server" not in tag.lower()
        ]
        if args.image_kind in {"runtime", "both"} and not runtime_matches:
            print(f"[missing-source] {case_id}", flush=True)
            continue
        runtime_matches.sort(key=lambda tag: ("43376f1-7645fe5-" not in tag, len(tag), tag))
        base_matches.sort(key=lambda tag: (not tag.endswith(":latest"), len(tag), tag))
        case_images: list[str] = []
        if args.image_kind in {"base", "both"}:
            if base_matches:
                case_images.append(base_matches[0])
            else:
                print(f"[missing-source-base] {case_id}", flush=True)
        if args.image_kind in {"runtime", "both"}:
            case_images.append(runtime_matches[0])
        selected.extend(case_images)
        if args.limit and len(selected) >= args.limit:
            selected = selected[: args.limit]
            break

    for number, image in enumerate(selected, 1):
        present = docker(args.target, "image", "inspect", image, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if present.returncode == 0:
            print(f"[{number}/{len(selected)} present] {image}", flush=True)
            continue
        free_gib = shutil.disk_usage(args.target_data_root).free / (1024 ** 3)
        if free_gib < args.min_free_gib:
            print(
                f"[space-guard] stopping before {image}: free={free_gib:.1f} GiB "
                f"minimum={args.min_free_gib:.1f} GiB",
                file=sys.stderr,
                flush=True,
            )
            return 3
        print(f"[{number}/{len(selected)} transfer] {image}", flush=True)
        source = subprocess.Popen(
            ["docker", "image", "save", image],
            env={**__import__("os").environ, "DOCKER_HOST": args.source},
            stdout=subprocess.PIPE,
        )
        assert source.stdout is not None
        target = subprocess.run(
            ["docker", "image", "load"],
            env={**__import__("os").environ, "DOCKER_HOST": args.target},
            stdin=source.stdout,
        )
        source.stdout.close()
        source_rc = source.wait()
        if source_rc or target.returncode:
            print(f"[transfer-failed] {image} save={source_rc} load={target.returncode}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
