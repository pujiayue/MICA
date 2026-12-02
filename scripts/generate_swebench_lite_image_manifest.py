#!/usr/bin/env python3
"""Generate SWE-bench Lite Docker image manifest.

SWE-bench harness 4.x uses different names for remote and local images:

remote namespace image:
  swebench/sweb.eval.x86_64.astropy_1776_astropy-12907:latest

local no-namespace image used with `--namespace none`:
  sweb.eval.x86_64.astropy__astropy-12907:latest

This script writes a TSV manifest with instance_id, remote_image, local_image,
and a safe tar filename for transfer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/swebench_lite_tasks.json")
    ap.add_argument("--output", default="data/swebench_lite_image_manifest.tsv")
    ap.add_argument("--arch", default="x86_64")
    ap.add_argument("--namespace", default="swebench")
    ap.add_argument("--tag", default="latest")
    args = ap.parse_args()

    tasks = json.loads(Path(args.tasks).read_text())
    ids = [t["instance_id"] if isinstance(t, dict) else str(t) for t in tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate instance_id in tasks")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("instance_id\tremote_image\tlocal_image\ttar_name\n")
        for tid in ids:
            remote = f"{args.namespace}/sweb.eval.{args.arch}.{tid.lower()}:{args.tag}".replace(
                "__", "_1776_"
            )
            local = f"sweb.eval.{args.arch}.{tid}:{args.tag}"
            safe = local.replace(":", "_").replace("/", "_") + ".tar.gz"
            f.write(f"{tid}\t{remote}\t{local}\t{safe}\n")

    print(f"Wrote {len(ids)} rows to {out}")


if __name__ == "__main__":
    main()
