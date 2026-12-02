#!/usr/bin/env python3
"""Check loaded SWE-bench Lite Docker images on this machine."""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


def image_exists(image: str) -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/swebench_lite_image_manifest.tsv")
    ap.add_argument("--missing-output", default="data/swebench_lite_missing_images.tsv")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if not manifest.exists():
        raise SystemExit(f"missing manifest: {manifest}")

    rows = list(csv.DictReader(manifest.open(), delimiter="\t"))
    local_ok = []
    remote_ok = []
    missing = []
    for row in rows:
        has_local = image_exists(row["local_image"])
        has_remote = image_exists(row["remote_image"])
        if has_local:
            local_ok.append(row)
        elif has_remote:
            remote_ok.append(row)
        else:
            missing.append(row)

    print(f"manifest rows: {len(rows)}")
    print(f"local no-namespace images loaded: {len(local_ok)}")
    print(f"remote namespace images loaded but not retagged: {len(remote_ok)}")
    print(f"missing images: {len(missing)}")

    out = Path(args.missing_output)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(missing)
    print(f"missing list: {out}")

    if missing:
        print("first missing:")
        for row in missing[:10]:
            print(f"  {row['instance_id']} -> {row['remote_image']}")


if __name__ == "__main__":
    main()
