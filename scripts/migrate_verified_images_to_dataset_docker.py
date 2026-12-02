#!/usr/bin/env python3
"""Migrate SWE-bench Verified images between local Docker daemons."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


DEFAULT_SOURCE = "unix:///tmp/xdg-run-1016/docker.sock"
DEFAULT_DESTINATION = "unix:///tmp/xdg-run-1016-datasets/docker.sock"


def docker_lines(host: str, *args: str) -> list[str]:
    env = os.environ | {"DOCKER_HOST": host}
    proc = subprocess.run(
        ["docker", *args],
        check=True,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
    )
    return [line for line in proc.stdout.splitlines() if line]


def custom_tag(instance_id: str) -> str:
    owner, issue = instance_id.split("__", 1)
    return f"{owner}_1776_{issue}"


def image_inventory(host: str) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for line in docker_lines(
        host,
        "image",
        "ls",
        "--no-trunc",
        "--format",
        "{{.Repository}}:{{.Tag}}\t{{.ID}}",
    ):
        ref, image_id = line.split("\t", 1)
        if ref.endswith(":<none>"):
            continue
        inventory[ref] = image_id.removeprefix("sha256:")
    return inventory


def selected_refs(inventory: dict[str, str], instances: list[str]) -> list[str]:
    tokens = tuple(custom_tag(instance_id) for instance_id in instances)
    selected = []
    for ref in inventory:
        if ref == "ghcr.io/openhands/eval-builder:43376f1":
            selected.append(ref)
            continue
        if not ref.startswith(
            (
                "swebench/sweb.eval.",
                "docker.io/swebench/sweb.eval.",
                "ghcr.io/openhands/eval-base:",
                "ghcr.io/openhands/eval-agent-server:",
                "ghcr.io/openhands/runtime:",
            )
        ):
            continue
        if any(token in ref for token in tokens):
            selected.append(ref)
    return sorted(selected)


def destination_refs(host: str) -> set[str]:
    return set(image_inventory(host))


def migrate_batch(
    source: str,
    destination: str,
    refs: list[str],
    log,
) -> None:
    source_env = os.environ | {"DOCKER_HOST": source}
    destination_env = os.environ | {"DOCKER_HOST": destination}
    print(f"migrating refs={len(refs)} first={refs[0]}", file=log, flush=True)
    save = subprocess.Popen(
        ["docker", "image", "save", *refs],
        env=source_env,
        stdout=subprocess.PIPE,
        stderr=log,
    )
    assert save.stdout is not None
    load = subprocess.Popen(
        ["docker", "image", "load"],
        env=destination_env,
        stdin=save.stdout,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    save.stdout.close()
    load_rc = load.wait()
    save_rc = save.wait()
    if save_rc or load_rc:
        raise RuntimeError(f"migration failed: save={save_rc} load={load_rc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--destination", default=DEFAULT_DESTINATION)
    parser.add_argument("--batch-images", type=int, default=8)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()

    instances = [
        line.strip()
        for line in args.instances.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(instances) != 500 or len(set(instances)) != 500:
        raise ValueError(f"expected 500 unique Verified IDs, got {len(instances)}")

    source_inventory = image_inventory(args.source)
    refs = selected_refs(source_inventory, instances)
    by_image: dict[str, list[str]] = defaultdict(list)
    for ref in refs:
        by_image[source_inventory[ref]].append(ref)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "instances": len(instances),
        "refs": len(refs),
        "unique_images": len(by_image),
        "source": args.source,
        "destination": args.destination,
        "images": [
            {"image_id": image_id, "refs": sorted(image_refs)}
            for image_id, image_refs in sorted(by_image.items())
        ],
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.inventory_only:
        print(
            f"inventory refs={len(refs)} unique_images={len(by_image)} "
            f"manifest={args.manifest}"
        )
        return 0

    migrated = destination_refs(args.destination)
    pending_groups = [
        image_refs
        for image_refs in by_image.values()
        if not all(ref in migrated for ref in image_refs)
    ]
    with args.log.open("a", encoding="utf-8") as log:
        print(
            f"inventory refs={len(refs)} unique_images={len(by_image)} "
            f"pending_images={len(pending_groups)}",
            file=log,
            flush=True,
        )
        for offset in range(0, len(pending_groups), args.batch_images):
            groups = pending_groups[offset : offset + args.batch_images]
            batch_refs = sorted({ref for group in groups for ref in group})
            migrate_batch(args.source, args.destination, batch_refs, log)
            migrated = destination_refs(args.destination)
            missing = [ref for ref in batch_refs if ref not in migrated]
            if missing:
                raise RuntimeError(f"destination validation failed: {missing[:5]}")
            print(
                f"completed_images={min(offset + len(groups), len(pending_groups))}/"
                f"{len(pending_groups)}",
                file=log,
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
