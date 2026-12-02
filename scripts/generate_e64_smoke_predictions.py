"""Generate a small official-harness smoke sample for E64.

The sample uses 10 unique tasks:
- 4 Qwen-only local successes
- 3 DeepSeek-only local successes
- 3 successes shared by both models

Each model gets a prediction file containing only tasks where that model has a
recovered non-empty patch. This keeps smoke runtime small while preserving the
Qwen/DeepSeek comparison.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
E64 = ROOT / "data" / "evaluation" / "e64_official_harness_full_20260624"
PRED = E64 / "predictions"
OUT = E64 / "smoke10"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(errors="ignore").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def main() -> None:
    qwen_pred = {row["instance_id"]: row for row in read_jsonl(PRED / "qwen_predictions.jsonl")}
    deep_pred = {row["instance_id"]: row for row in read_jsonl(PRED / "deepseek_predictions.jsonl")}
    qwen_manifest = {row["instance_id"]: row for row in read_jsonl(PRED / "qwen_manifest.jsonl")}
    deep_manifest = {row["instance_id"]: row for row in read_jsonl(PRED / "deepseek_manifest.jsonl")}

    buckets: dict[str, list[str]] = defaultdict(list)
    for task_id in sorted(set(qwen_pred) & set(deep_pred)):
        q_ok = qwen_manifest[task_id]["local_final_success"] and qwen_manifest[task_id]["patch_chars"] > 0
        d_ok = deep_manifest[task_id]["local_final_success"] and deep_manifest[task_id]["patch_chars"] > 0
        if q_ok and d_ok:
            buckets["both"].append(task_id)
        elif q_ok:
            buckets["qwen_only"].append(task_id)
        elif d_ok:
            buckets["deepseek_only"].append(task_id)

    selected = {
        "qwen_only": buckets["qwen_only"][:4],
        "deepseek_only": buckets["deepseek_only"][:3],
        "both": buckets["both"][:3],
    }
    selected_ids = selected["qwen_only"] + selected["deepseek_only"] + selected["both"]

    qwen_rows = [qwen_pred[task_id] for task_id in selected["qwen_only"] + selected["both"]]
    deep_rows = [deep_pred[task_id] for task_id in selected["deepseek_only"] + selected["both"]]

    write_jsonl(OUT / "qwen_smoke_predictions.jsonl", qwen_rows)
    write_jsonl(OUT / "deepseek_smoke_predictions.jsonl", deep_rows)
    (OUT / "sample_manifest.json").write_text(
        json.dumps(
            {
                "unique_tasks": len(selected_ids),
                "selected": selected,
                "qwen_predictions": len(qwen_rows),
                "deepseek_predictions": len(deep_rows),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {OUT}")
    print(json.dumps({"selected": selected, "qwen_predictions": len(qwen_rows), "deepseek_predictions": len(deep_rows)}, indent=2))


if __name__ == "__main__":
    main()
