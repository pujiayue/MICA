"""
populate_contrastive_memory.py — Load successful training trajectories into ContrastiveMemory.

Usage:
  python scripts/populate_contrastive_memory.py
  python scripts/populate_contrastive_memory.py --traj-dir data/trajectories/train --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", default="data/trajectories/train",
                    help="Directory of trajectory JSONL files")
    ap.add_argument("--memory-dir", default="data/contrastive_memory")
    ap.add_argument("--min-patch-chars", type=int, default=50,
                    help="Minimum patch length to include (chars)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Scan only, don't write to memory")
    ap.add_argument("--also-failed", action="store_true",
                    help="Also add failed trajectories (for contrastive analysis)")
    args = ap.parse_args()

    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    cm = ContrastiveMemory(memory_dir=args.memory_dir)
    existing_ids = {e.trajectory_id for e in cm._entries}
    print(f"[INFO] ContrastiveMemory: {len(existing_ids)} existing entries")

    traj_dir = Path(args.traj_dir)
    files = sorted(traj_dir.glob("*.jsonl"))
    print(f"[INFO] Scanning {len(files)} trajectory files in {traj_dir}")

    added = 0
    skipped_existing = 0
    skipped_no_patch = 0
    skipped_failed = 0

    for fp in files:
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception as e:
            print(f"  SKIP {fp.name}: load error ({e})")
            continue

        if meta.trajectory_id in existing_ids:
            skipped_existing += 1
            continue

        if not meta.success and not args.also_failed:
            skipped_failed += 1
            continue

        # Get final_patch from finish record
        final_patch = ""
        with open(fp) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if d.get("record_type") == "finish":
                        final_patch = d.get("final_patch", "") or ""
                except Exception:
                    pass

        if meta.success and len(final_patch) < args.min_patch_chars:
            skipped_no_patch += 1
            print(f"  SKIP {meta.task_id}: success but patch too short ({len(final_patch)} chars)")
            continue

        if args.dry_run:
            print(f"  [dry-run] WOULD ADD {meta.task_id}: success={meta.success}, "
                  f"patch={len(final_patch)}b, steps={len(steps)}")
            added += 1
            continue

        try:
            cm.add_trajectory(str(fp), final_patch=final_patch)
            print(f"  ADDED {meta.task_id}: success={meta.success}, "
                  f"patch={len(final_patch)}b, steps={len(steps)}")
            added += 1
        except Exception as e:
            print(f"  ERROR adding {meta.task_id}: {e}")

    print()
    print("=" * 50)
    print(f"Added:            {added}")
    print(f"Skipped (exist):  {skipped_existing}")
    print(f"Skipped (failed): {skipped_failed}")
    print(f"Skipped (no patch): {skipped_no_patch}")
    print(f"Total in memory:  {len(cm._entries) + (added if args.dry_run else 0)}")


if __name__ == "__main__":
    main()
