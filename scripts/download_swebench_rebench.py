"""
download_swebench_rebench.py — 下载 SWE-rebench 数据集并保存为本地 JSONL

SWE-rebench: 1,492 tasks，与 SWE-bench-lite 完全相同的 12 repos（django/sympy/matplotlib 等）
数据集地址: https://huggingface.co/datasets/zhu111/SWE-rebench

用法（需要联网，关闭离线模式）：
  uv run python scripts/download_swebench_rebench.py --output data/swebench_rebench.jsonl

注意：此脚本会临时关闭 HF_HUB_OFFLINE 以允许下载。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# 联网下载模式：清除离线标志
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
for _v in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_v, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/swebench_rebench.jsonl")
    parser.add_argument("--dataset", default="nebius/SWE-rebench",
                        help="HuggingFace dataset name (default: nebius/SWE-rebench)")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[download] Loading {args.dataset} split={args.split} ...")
    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split)
    print(f"[download] {len(ds)} tasks loaded")

    repos = {}
    with open(out_path, "w") as f:
        for task in ds:
            record = dict(task)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            repo = record.get("repo", "?")
            repos[repo] = repos.get(repo, 0) + 1

    print(f"[download] Saved {len(ds)} tasks → {out_path}")
    print("[download] Repo distribution:")
    for repo, cnt in sorted(repos.items(), key=lambda x: -x[1]):
        print(f"  {repo}: {cnt}")


if __name__ == "__main__":
    main()
