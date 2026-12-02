"""Validate error_type distribution across benchmarks (Phase 3.5.5).

Reads labeled failure JSONL files from data/labeled/ and prints a
cross-benchmark breakdown table of error_type frequencies.

Usage:
    uv run python scripts/validate_error_distribution.py \
        --labeled-dir data/labeled \
        [--expected-coverage coverage_matrix.json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ERROR_TYPES = [
    "wrong_tool_call",
    "incomplete_plan",
    "hallucination",
    "wrong_file",
    "missing_context",
]

# Expected complementarity: True = benchmark covers this type well
EXPECTED_COVERAGE: dict[str, dict[str, bool]] = {
    "swebench_lite":    {"wrong_tool_call": True,  "incomplete_plan": True,  "hallucination": True,  "wrong_file": True,  "missing_context": True},
    "tau_bench_airline": {"wrong_tool_call": True,  "incomplete_plan": True,  "hallucination": True,  "wrong_file": False, "missing_context": True},
    "intercode_bash":   {"wrong_tool_call": True,  "incomplete_plan": True,  "hallucination": True,  "wrong_file": True,  "missing_context": False},
}


def load_labeled_failures(labeled_dir: Path) -> dict[str, list[dict]]:
    """Load all labeled failure records, grouped by benchmark."""
    by_benchmark: dict[str, list[dict]] = defaultdict(list)

    for fpath in sorted(labeled_dir.glob("*.jsonl")):
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                bench = record.get("benchmark", "unknown")
                by_benchmark[bench].append(record)

    return dict(by_benchmark)


def compute_distribution(failures: list[dict]) -> Counter:
    counter: Counter = Counter()
    for rec in failures:
        etype = rec.get("error_type") or rec.get("failure_type") or "unknown"
        counter[etype] += 1
    return counter


def print_table(by_benchmark: dict[str, list[dict]]) -> None:
    benchmarks = list(by_benchmark.keys())
    if not benchmarks:
        print("No labeled failure data found.")
        return

    # Collect all error types seen
    all_types = set(ERROR_TYPES)
    for failures in by_benchmark.values():
        for rec in failures:
            etype = rec.get("error_type") or rec.get("failure_type")
            if etype:
                all_types.add(etype)

    distributions = {b: compute_distribution(f) for b, f in by_benchmark.items()}

    col_w = 22
    type_w = 20
    header = f"{'error_type':<{type_w}}" + "".join(f"{b:<{col_w}}" for b in benchmarks)
    print("\n" + "=" * len(header))
    print("Error Type Distribution Across Benchmarks")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for etype in sorted(all_types):
        row = f"{etype:<{type_w}}"
        for bench in benchmarks:
            dist = distributions[bench]
            total = sum(dist.values()) or 1
            count = dist.get(etype, 0)
            pct = count / total * 100
            row += f"{count:>5} ({pct:5.1f}%)     "
        print(row)

    print("-" * len(header))
    totals = f"{'TOTAL':<{type_w}}" + "".join(
        f"{sum(distributions[b].values()):>{col_w - 1}} " for b in benchmarks
    )
    print(totals)
    print("=" * len(header))

    # Complementarity check
    print("\nComplementarity Check (expected coverage):")
    for bench in benchmarks:
        dist = distributions[bench]
        covered = [et for et in ERROR_TYPES if dist.get(et, 0) > 0]
        expected = [et for et in ERROR_TYPES if EXPECTED_COVERAGE.get(bench, {}).get(et, False)]
        missing = set(expected) - set(covered)
        status = "✓ OK" if not missing else f"⚠ missing: {', '.join(missing)}"
        print(f"  {bench}: {status}")


def synthetic_estimate() -> None:
    """Print estimated distribution when no real labeled data exists yet."""
    print("\n[Synthetic estimate — no labeled data found]")
    print(
        "Based on benchmark design, expected error type coverage:\n"
        "\n"
        "| error_type         | SWE-Bench | τ-bench | InterCode |\n"
        "|--------------------|-----------|---------|----------|\n"
        "| wrong_tool_call    |  ✅       |  ✅✅   |  ✅      |\n"
        "| incomplete_plan    |  ✅✅     |  ✅     |  ✅      |\n"
        "| hallucination      |  ✅       |  ✅     |  ✅      |\n"
        "| wrong_file         |  ✅✅     |  —      |  ✅      |\n"
        "| missing_context    |  ✅       |  ✅     |  —       |\n"
        "\n"
        "τ-bench adds: wrong_tool_call (tool-call-heavy domain) + missing_context\n"
        "InterCode adds: wrong_file (path/command errors) + wrong_tool_call\n"
        "Together, all 5 error types are complementarily covered."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate error type distribution")
    parser.add_argument("--labeled-dir", default="data/labeled", help="Labeled failures dir")
    args = parser.parse_args()

    labeled_dir = Path(args.labeled_dir)
    if not labeled_dir.exists():
        print(f"Labeled dir not found: {labeled_dir}")
        synthetic_estimate()
        return

    by_benchmark = load_labeled_failures(labeled_dir)
    if not any(by_benchmark.values()):
        synthetic_estimate()
        return

    print_table(by_benchmark)


if __name__ == "__main__":
    main()
