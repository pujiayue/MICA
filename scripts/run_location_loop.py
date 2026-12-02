"""
批量对失败轨迹运行 Error Location Loop，输出带标注的训练数据。

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready

    # 全量处理（断点续跑）
    uv run python scripts/run_location_loop.py --skip-existing

    # 调试：只处理前 10 条
    uv run python scripts/run_location_loop.py --limit 10

    # 并发 4 个 worker（I/O-bound，适合高并发 LLM 调用）
    uv run python scripts/run_location_loop.py --workers 4

    # 只打印会处理哪些轨迹，不实际运行
    uv run python scripts/run_location_loop.py --dry-run

输出：
    data/labeled/train_labeled.jsonl    — 有效标注（exhausted=False）
    data/labeled/exhausted.jsonl        — 穷尽样本（exhausted=True）
    data/labeled/error_type_stats.json  — 全量统计（含历史已处理条目）
    logs/phase2_error_location/         — 每条轨迹的逐轮 JSONL 日志
"""

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Clear SOCKS/HTTP proxy vars — these break the OpenAI client's httpx transport.
# Must be done before any OpenAI/httpx import.
for _proxy_key in (
    "ALL_PROXY", "all_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "SOCKS_PROXY", "socks_proxy",
):
    os.environ.pop(_proxy_key, None)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> tuple[dict, dict]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg["llm"]["error_locator"], cfg["llm"]["act_agent"]


# ---------------------------------------------------------------------------
# Trajectory discovery
# ---------------------------------------------------------------------------


def _read_last_line(path: Path) -> str:
    """Return the last non-empty line of a file, seeking from the end."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return ""
        pos = size - 1
        # skip trailing newlines / spaces
        while pos > 0:
            f.seek(pos)
            if f.read(1) not in (b"\n", b"\r", b" "):
                break
            pos -= 1
        # walk back to start of the last line
        while pos > 0:
            f.seek(pos - 1)
            if f.read(1) == b"\n":
                break
            pos -= 1
        f.seek(pos)
        return f.read().decode("utf-8").strip()


def _get_traj_id(path: Path) -> str:
    """Return trajectory_id from the first line of a JSONL file."""
    try:
        with open(path) as f:
            first = json.loads(f.readline())
        return first.get("trajectory_id", "")
    except Exception:
        return ""


def get_failed_trajectories(traj_dir: Path) -> list[Path]:
    """Return trajectory files where the finish record has success=False.

    Reads only the last line of each file for efficiency.
    """
    failed = []
    for path in sorted(traj_dir.glob("*.jsonl")):
        try:
            last = _read_last_line(path)
            if not last:
                continue
            rec = json.loads(last)
            if rec.get("record_type") == "finish" and rec.get("success") is False:
                failed.append(path)
        except Exception:
            continue
    return failed


def load_existing_ids(labeled_path: Path, exhausted_path: Path) -> set[str]:
    """Collect already-processed trajectory IDs from both output files."""
    ids: set[str] = set()
    for path in (labeled_path, exhausted_path):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                ids.add(json.loads(line)["trajectory_id"])
            except Exception:
                pass
    return ids


# ---------------------------------------------------------------------------
# Stats  (always recomputed from output files, not from in-memory results)
# ---------------------------------------------------------------------------


def compute_stats_from_files(
    labeled_path: Path, exhausted_path: Path
) -> dict:
    """Recompute comprehensive stats from the accumulated output JSONL files.

    This is always accurate, even when runs use --skip-existing.
    """
    labeled: list[dict] = []
    exhausted: list[dict] = []

    for path, bucket in ((labeled_path, labeled), (exhausted_path, exhausted)):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    bucket.append(json.loads(line))
                except Exception:
                    pass

    total = len(labeled) + len(exhausted)
    type_counter: Counter = Counter(
        e["error_type"] for e in labeled if e.get("error_type")
    )
    rounds_list = [e["rounds_used"] for e in labeled if "rounds_used" in e]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_processed": total,
        "labeled_count": len(labeled),
        "exhausted_count": len(exhausted),
        "exhausted_rate": round(len(exhausted) / total, 4) if total else 0.0,
        "error_type_distribution": dict(type_counter.most_common()),
        "avg_rounds_labeled": (
            round(sum(rounds_list) / len(rounds_list), 2) if rounds_list else 0.0
        ),
        "max_rounds_labeled": max(rounds_list, default=0),
    }


# ---------------------------------------------------------------------------
# Single-trajectory processing
# ---------------------------------------------------------------------------


def process_one(
    traj_path: Path,
    loop,  # LocationLoop instance
    labeled_path: Path,
    exhausted_path: Path,
    write_lock: threading.Lock,
) -> dict:
    """Run LocationLoop on one trajectory and append to output files.

    Returns a summary dict for progress reporting.
    """
    traj_id = _get_traj_id(traj_path)
    t0 = time.time()
    try:
        result = loop.run(str(traj_path))
    except Exception as exc:
        return {"path": str(traj_path), "traj_id": traj_id, "status": "error", "error": str(exc)}

    elapsed = round(time.time() - t0, 1)

    if result.exhausted:
        entry = {
            "trajectory_id": result.trajectory_id,
            "task_id": result.task_id,
            "exhausted": True,
            "rounds_used": result.rounds_used,
        }
        with write_lock:
            with open(exhausted_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return {
            "path": str(traj_path), "traj_id": traj_id,
            "status": "exhausted", "rounds": result.rounds_used, "elapsed": elapsed,
        }
    else:
        entry = {
            "trajectory_id": result.trajectory_id,
            "task_id": result.task_id,
            "error_step_id": result.error_step_id,
            "error_step_index": result.error_step_index,
            "error_type": result.error_type,
            "exhausted": False,
            "rounds_used": result.rounds_used,
        }
        with write_lock:
            with open(labeled_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return {
            "path": str(traj_path), "traj_id": traj_id,
            "status": "labeled", "error_type": result.error_type,
            "step_index": result.error_step_index, "rounds": result.rounds_used,
            "elapsed": elapsed,
        }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run(args):
    locator_config, replay_config = load_config(args.config)

    from mica.error_locator.location_loop import LocationLoop

    traj_dir = Path(args.traj_dir)
    labeled_path = Path("data/labeled/train_labeled.jsonl")
    exhausted_path = Path("data/labeled/exhausted.jsonl")
    labeled_path.parent.mkdir(parents=True, exist_ok=True)

    all_failed = get_failed_trajectories(traj_dir)
    print(f"Found {len(all_failed)} failed trajectories in {traj_dir}")

    existing_ids: set[str] = set()
    if args.skip_existing:
        existing_ids = load_existing_ids(labeled_path, exhausted_path)
        print(f"Skipping {len(existing_ids)} already-processed trajectories")

    to_process = [
        p for p in all_failed
        if not args.skip_existing or _get_traj_id(p) not in existing_ids
    ]

    if args.limit:
        to_process = to_process[: args.limit]

    print(f"Will process {len(to_process)} trajectories (workers={args.workers})")

    if args.dry_run:
        for p in to_process:
            print(f"  [dry-run] {p.name}  id={_get_traj_id(p)}")
        return

    if not to_process:
        print("Nothing to process.")
        _finalize_stats(labeled_path, exhausted_path)
        return

    # Build one LocationLoop per worker (each has its own LLM client)
    loops = [
        LocationLoop(
            locator_config=locator_config,
            replay_config=replay_config,
            log_dir="logs/phase2_error_location",
            replay_output_dir=str(traj_dir / "replays"),
            skip_replay=args.skip_replay,
        )
        for _ in range(args.workers)
    ]

    write_lock = threading.Lock()
    total = len(to_process)
    done = 0
    labeled_n = 0
    exhausted_n = 0

    def _loop_for(idx: int):
        return loops[idx % args.workers]

    if args.workers == 1:
        for i, traj_path in enumerate(to_process):
            summary = process_one(traj_path, loops[0], labeled_path, exhausted_path, write_lock)
            done += 1
            _print_progress(i + 1, total, summary)
            if summary["status"] == "labeled":
                labeled_n += 1
            elif summary["status"] == "exhausted":
                exhausted_n += 1
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_one, p, _loop_for(i), labeled_path, exhausted_path, write_lock
                ): (i, p)
                for i, p in enumerate(to_process)
            }
            completed = 0
            for future in as_completed(futures):
                completed += 1
                summary = future.result()
                _print_progress(completed, total, summary)
                if summary["status"] == "labeled":
                    labeled_n += 1
                elif summary["status"] == "exhausted":
                    exhausted_n += 1

    _finalize_stats(labeled_path, exhausted_path)
    print(f"\nDone — labeled: {labeled_n}, exhausted: {exhausted_n}, "
          f"errors: {total - labeled_n - exhausted_n}")


def _print_progress(n: int, total: int, summary: dict) -> None:
    status = summary["status"]
    name = Path(summary["path"]).name
    prefix = f"[{n}/{total}] {name}"
    if status == "labeled":
        print(f"{prefix} → step {summary['step_index']} ({summary['error_type']}) "
              f"in {summary['rounds']} rounds, {summary['elapsed']}s")
    elif status == "exhausted":
        print(f"{prefix} → exhausted ({summary['rounds']} rounds, {summary['elapsed']}s)")
    else:
        print(f"{prefix} → ERROR: {summary.get('error', '?')}")


def _finalize_stats(labeled_path: Path, exhausted_path: Path) -> None:
    stats = compute_stats_from_files(labeled_path, exhausted_path)
    stats_path = Path("data/labeled/error_type_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nStats ({stats['labeled_count']} labeled / {stats['exhausted_count']} exhausted):")
    for k, v in stats["error_type_distribution"].items():
        pct = round(v / stats["labeled_count"] * 100, 1) if stats["labeled_count"] else 0
        print(f"  {k:<22} {v:>4}  ({pct}%)")
    print(f"  avg rounds (labeled)   {stats['avg_rounds_labeled']}")
    print(f"  exhausted rate         {stats['exhausted_rate']:.1%}")
    print(f"\nStats written → {stats_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Run Error Location Loop on all failed trajectories"
    )
    parser.add_argument(
        "--traj-dir", default="data/trajectories/train",
        help="Directory containing trajectory JSONL files",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N trajectories (debugging)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip trajectories already in labeled/exhausted output files",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of concurrent workers (LLM calls are I/O-bound; default 1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be processed without running",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to MICA config.yaml",
    )
    parser.add_argument(
        "--skip-replay", action="store_true",
        help="Skip replay verification; trust LLM answer directly (fast mode, 1 LLM call/trajectory)",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
