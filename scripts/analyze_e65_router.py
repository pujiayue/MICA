"""Offline E65/E66 routing analysis for E63 Qwen/DeepSeek CA-rewind results."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evaluation" / "e65_offline_router_20260624"

QWEN_RESULTS = ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_qwen_swebench300_20260616_153554/results.jsonl"
DEEPSEEK_RESULTS = (
    ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_deepseek_swebench300_20260617_020556/results.jsonl",
    ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_deepseek_swebench300_20260618_153558/results.jsonl",
)


def read_results(paths: tuple[Path, ...] | Path) -> dict[str, dict]:
    if isinstance(paths, Path):
        paths = (paths,)
    rows: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["task_id"]] = row
    return rows


def repo_of(task_id: str) -> str:
    return task_id.split("__", 1)[0]


def pct(n: int, d: int) -> str:
    return f"{n / max(d, 1) * 100:.1f}%"


def main() -> None:
    qwen = read_results(QWEN_RESULTS)
    deepseek = read_results(DEEPSEEK_RESULTS)
    task_ids = sorted(set(qwen) & set(deepseek))

    rows = []
    by_repo: dict[str, Counter] = defaultdict(Counter)
    global_counts = Counter()
    for task_id in task_ids:
        q = bool(qwen[task_id].get("final_success"))
        d = bool(deepseek[task_id].get("final_success"))
        repo = repo_of(task_id)
        rows.append({"task_id": task_id, "repo": repo, "qwen": q, "deepseek": d, "oracle": q or d})
        by_repo[repo]["n"] += 1
        by_repo[repo]["qwen"] += q
        by_repo[repo]["deepseek"] += d
        by_repo[repo]["oracle"] += q or d
        global_counts["n"] += 1
        global_counts["qwen"] += q
        global_counts["deepseek"] += d
        global_counts["oracle"] += q or d

    optimistic_repo_router = 0
    loo_repo_router = 0
    routed_rows = []
    for row in rows:
        repo_counts = by_repo[row["repo"]]
        optimistic_choice = "qwen" if repo_counts["qwen"] >= repo_counts["deepseek"] else "deepseek"
        optimistic_ok = row[optimistic_choice]
        optimistic_repo_router += optimistic_ok

        q_hist = repo_counts["qwen"] - int(row["qwen"])
        d_hist = repo_counts["deepseek"] - int(row["deepseek"])
        n_hist = repo_counts["n"] - 1
        if n_hist > 0:
            loo_choice = "qwen" if q_hist >= d_hist else "deepseek"
        else:
            gq = global_counts["qwen"] - int(row["qwen"])
            gd = global_counts["deepseek"] - int(row["deepseek"])
            loo_choice = "qwen" if gq >= gd else "deepseek"
        loo_ok = row[loo_choice]
        loo_repo_router += loo_ok

        routed_rows.append({
            **row,
            "optimistic_repo_choice": optimistic_choice,
            "optimistic_repo_success": optimistic_ok,
            "loo_repo_choice": loo_choice,
            "loo_repo_success": loo_ok,
        })

    repo_table = []
    for repo, c in sorted(by_repo.items(), key=lambda item: (-item[1]["oracle"], item[0])):
        repo_table.append({
            "repo": repo,
            "n": c["n"],
            "qwen": c["qwen"],
            "deepseek": c["deepseek"],
            "oracle": c["oracle"],
            "best": "qwen" if c["qwen"] >= c["deepseek"] else "deepseek",
            "qwen_rate": c["qwen"] / c["n"],
            "deepseek_rate": c["deepseek"] / c["n"],
            "oracle_rate": c["oracle"] / c["n"],
        })

    summary = {
        "n": global_counts["n"],
        "qwen": global_counts["qwen"],
        "deepseek": global_counts["deepseek"],
        "oracle": global_counts["oracle"],
        "optimistic_repo_router": optimistic_repo_router,
        "leave_one_out_repo_router": loo_repo_router,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "per_task_routing.jsonl").write_text("\n".join(json.dumps(r) for r in routed_rows) + "\n")
    (OUT / "per_repo.jsonl").write_text("\n".join(json.dumps(r) for r in repo_table) + "\n")

    lines = [
        "# E65/E66 Offline Router Analysis",
        "",
        f"- Tasks: {summary['n']}",
        f"- Qwen: {summary['qwen']}/{summary['n']} = {pct(summary['qwen'], summary['n'])}",
        f"- DeepSeek: {summary['deepseek']}/{summary['n']} = {pct(summary['deepseek'], summary['n'])}",
        f"- Oracle union: {summary['oracle']}/{summary['n']} = {pct(summary['oracle'], summary['n'])}",
        f"- Repo router, optimistic in-sample: {summary['optimistic_repo_router']}/{summary['n']} = {pct(summary['optimistic_repo_router'], summary['n'])}",
        f"- Repo router, leave-one-out: {summary['leave_one_out_repo_router']}/{summary['n']} = {pct(summary['leave_one_out_repo_router'], summary['n'])}",
        "",
        "| repo | n | qwen | deepseek | oracle | best |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in repo_table:
        lines.append(
            f"| {r['repo']} | {r['n']} | {r['qwen']} ({pct(r['qwen'], r['n'])}) | "
            f"{r['deepseek']} ({pct(r['deepseek'], r['n'])}) | "
            f"{r['oracle']} ({pct(r['oracle'], r['n'])}) | {r['best']} |"
        )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
