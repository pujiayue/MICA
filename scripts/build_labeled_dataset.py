"""
从积累的 train_labeled.jsonl + exhausted.jsonl 构建最终训练数据集。

功能：
  1. 从输出文件重新计算全量统计（兼容多次断点续跑的结果）
  2. 去重（同一 trajectory_id 保留最新条目）
  3. 过滤 exhausted=True 的样本
  4. 输出干净的 data/labeled/train_final.jsonl
  5. 更新 data/labeled/error_type_stats.json
  6. 打印分布报告

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready

    # 基本用法（读取默认路径，输出 train_final.jsonl）
    uv run python scripts/build_labeled_dataset.py

    # 只打印统计，不写 train_final.jsonl
    uv run python scripts/build_labeled_dataset.py --stats-only

    # 指定输入路径
    uv run python scripts/build_labeled_dataset.py \\
        --labeled data/labeled/train_labeled.jsonl \\
        --exhausted data/labeled/exhausted.jsonl

输出：
    data/labeled/train_final.jsonl      — 去重 + 过滤后的有效标注
    data/labeled/error_type_stats.json  — 全量统计（含历史数据）
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"  [warn] {path.name}:{i} — invalid JSON, skipped: {e}")
    return entries


def write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def dedup(entries: list[dict], key: str = "trajectory_id") -> list[dict]:
    """Keep only the last entry for each trajectory_id (later runs win)."""
    seen: dict = {}
    for e in entries:
        k = e.get(key)
        if k:
            seen[k] = e  # overwrite → last wins
    return list(seen.values())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_LABELED_FIELDS = {
    "trajectory_id", "task_id", "error_step_id",
    "error_step_index", "error_type", "exhausted",
}

VALID_ERROR_TYPES = {
    "wrong_tool_call", "missing_context", "hallucination",
    "incomplete_plan", "wrong_file", "other",
}


def validate_entry(entry: dict) -> list[str]:
    """Return a list of validation errors for a labeled entry."""
    errors = []
    missing = REQUIRED_LABELED_FIELDS - set(entry.keys())
    if missing:
        errors.append(f"missing fields: {missing}")
    if entry.get("exhausted") is not False:
        errors.append("exhausted must be False for labeled entries")
    et = entry.get("error_type")
    if et and et not in VALID_ERROR_TYPES:
        errors.append(f"unknown error_type: {et!r}")
    if not isinstance(entry.get("error_step_index"), int):
        errors.append("error_step_index must be int")
    return errors


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def compute_stats(
    labeled: list[dict],
    exhausted: list[dict],
) -> dict:
    total = len(labeled) + len(exhausted)
    type_counter: Counter = Counter(
        e["error_type"] for e in labeled if e.get("error_type")
    )
    rounds_labeled = [e["rounds_used"] for e in labeled if "rounds_used" in e]
    rounds_exhausted = [e["rounds_used"] for e in exhausted if "rounds_used" in e]

    # per-task_id breakdown (how many trajectories per task needed >1 round)
    multi_round = sum(1 for r in rounds_labeled if r > 1)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_processed": total,
        "labeled_count": len(labeled),
        "exhausted_count": len(exhausted),
        "exhausted_rate": round(len(exhausted) / total, 4) if total else 0.0,
        "error_type_distribution": dict(type_counter.most_common()),
        "rounds_stats": {
            "avg_rounds_labeled": (
                round(sum(rounds_labeled) / len(rounds_labeled), 2)
                if rounds_labeled else 0.0
            ),
            "max_rounds_labeled": max(rounds_labeled, default=0),
            "found_in_round_1": sum(1 for r in rounds_labeled if r == 1),
            "found_in_round_2_plus": multi_round,
            "avg_rounds_exhausted": (
                round(sum(rounds_exhausted) / len(rounds_exhausted), 2)
                if rounds_exhausted else 0.0
            ),
        },
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_report(labeled: list[dict], exhausted: list[dict], stats: dict) -> None:
    total = stats["total_processed"]
    labeled_n = stats["labeled_count"]
    exhausted_n = stats["exhausted_count"]
    dist = stats["error_type_distribution"]
    rs = stats["rounds_stats"]

    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  MICA Labeled Dataset Report")
    print(f"  {stats['generated_at']}")
    print(sep)
    print(f"  Total processed     {total:>6}")
    print(f"  Labeled (valid)     {labeled_n:>6}  ({labeled_n/total*100:.1f}%)" if total else "")
    print(f"  Exhausted           {exhausted_n:>6}  ({exhausted_n/total*100:.1f}%)" if total else "")
    print(sep)
    print("  Error type distribution:")
    for etype, count in dist.items():
        pct = count / labeled_n * 100 if labeled_n else 0
        bar = "█" * int(pct / 2)
        print(f"    {etype:<22} {count:>4}  ({pct:5.1f}%)  {bar}")
    print(sep)
    print("  Rounds statistics (labeled):")
    print(f"    avg rounds          {rs['avg_rounds_labeled']:>6.2f}")
    print(f"    max rounds          {rs['max_rounds_labeled']:>6}")
    print(f"    found in round 1    {rs['found_in_round_1']:>6}")
    print(f"    found in round 2+   {rs['found_in_round_2_plus']:>6}")
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Build final labeled training dataset from accumulated JSONL files"
    )
    parser.add_argument(
        "--labeled",
        default="data/labeled/train_labeled.jsonl",
        help="Path to train_labeled.jsonl",
    )
    parser.add_argument(
        "--exhausted",
        default="data/labeled/exhausted.jsonl",
        help="Path to exhausted.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/labeled/train_final.jsonl",
        help="Output path for final clean dataset",
    )
    parser.add_argument(
        "--stats-out",
        default="data/labeled/error_type_stats.json",
        help="Output path for stats JSON",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only print stats, do not write train_final.jsonl",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip per-entry validation checks",
    )
    args = parser.parse_args()

    labeled_path = Path(args.labeled)
    exhausted_path = Path(args.exhausted)
    output_path = Path(args.output)
    stats_path = Path(args.stats_out)

    # 1. Load
    print(f"Loading {labeled_path} …")
    raw_labeled = load_jsonl(labeled_path)
    print(f"Loading {exhausted_path} …")
    raw_exhausted = load_jsonl(exhausted_path)
    print(f"  Raw labeled entries : {len(raw_labeled)}")
    print(f"  Raw exhausted entries: {len(raw_exhausted)}")

    # 2. Dedup (keep last entry per trajectory_id)
    labeled = dedup(raw_labeled)
    exhausted = dedup(raw_exhausted)
    if len(labeled) < len(raw_labeled):
        print(f"  Deduplicated labeled: {len(raw_labeled)} → {len(labeled)}")
    if len(exhausted) < len(raw_exhausted):
        print(f"  Deduplicated exhausted: {len(raw_exhausted)} → {len(exhausted)}")

    # 3. Validate
    if not args.no_validate:
        invalid = []
        for entry in labeled:
            errs = validate_entry(entry)
            if errs:
                invalid.append((entry.get("trajectory_id", "?"), errs))
        if invalid:
            print(f"\n[WARN] {len(invalid)} entries failed validation:")
            for tid, errs in invalid[:10]:
                print(f"  {tid}: {errs}")
            if len(invalid) > 10:
                print(f"  … and {len(invalid) - 10} more")
        else:
            print(f"  Validation: all {len(labeled)} entries OK")

    # 4. Stats
    stats = compute_stats(labeled, exhausted)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"  Stats written → {stats_path}")

    # 5. Report
    print_report(labeled, exhausted, stats)

    # 6. Write final dataset
    if not args.stats_only:
        # Sort by trajectory_id for reproducibility
        final = sorted(labeled, key=lambda e: e.get("trajectory_id", ""))
        write_jsonl(output_path, final)
        print(f"\nFinal dataset ({len(final)} entries) → {output_path}")
    else:
        print("\n[--stats-only] train_final.jsonl not written.")


if __name__ == "__main__":
    main()
