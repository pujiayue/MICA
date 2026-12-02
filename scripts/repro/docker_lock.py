#!/usr/bin/env python3
"""Capture or verify local Docker images without contacting a registry."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from paths import REPO_ROOT


LOCK = REPO_ROOT / "runtime/manifests/docker-images.lock.json"


def inspect(reference: str) -> dict[str, object]:
    run = subprocess.run(
        ["docker", "image", "inspect", reference], check=True, text=True, capture_output=True
    )
    row = json.loads(run.stdout)[0]
    return {
        "reference": reference,
        "id": row["Id"],
        "repo_digests": sorted(row.get("RepoDigests") or []),
        "created": row.get("Created"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", nargs="+", metavar="IMAGE")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if bool(args.write) == bool(args.verify):
        parser.error("choose exactly one of --write or --verify")
    if args.write:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "images": [inspect(reference) for reference in args.write],
        }
        LOCK.write_text(json.dumps(payload, indent=2) + "\n")
        print(LOCK.relative_to(REPO_ROOT))
        return 0
    failures = []
    for item in json.loads(LOCK.read_text()).get("images", []):
        try:
            current = inspect(item["id"])
        except subprocess.CalledProcessError:
            failures.append(item["reference"])
            continue
        if current["id"] != item["id"]:
            failures.append(item["reference"])
    print(json.dumps({"status": "ok" if not failures else "fail", "missing": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
