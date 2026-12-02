"""
生成 SWE-Bench-Lite 训练/测试集划分，写入 data/splits.json。

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready
    uv run python scripts/generate_splits.py

    # 使用自定义大小
    uv run python scripts/generate_splits.py --train 200 --test 100 --seed 42

说明：
    - 如果 data/splits.json 已存在，默认跳过（使用 --force 强制重新生成）
    - 如果 swebench 包未安装但 data/swebench_lite_tasks.json 存在，从缓存加载
    - 任务总量约 300，7:3 划分 ≈ 200 train / 100 test
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 确保 mica_project 在路径中
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# swebench 使用 httpx；SOCKS proxy (all_proxy) 需要 socksio，未安装时报错，清除之。
# HTTP proxy 保留，确保 HuggingFace / GitHub 可达。
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def main():
    parser = argparse.ArgumentParser(description="生成 SWE-Bench-Lite train/test 划分")
    parser.add_argument("--train", type=int, default=200, help="训练集大小（默认 200）")
    parser.add_argument("--test", type=int, default=100, help="测试集大小（默认 100）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--data-dir", default="data", help="数据目录（默认 data/）")
    parser.add_argument("--force", action="store_true", help="强制重新生成，即使已存在")
    args = parser.parse_args()

    splits_file = Path(args.data_dir) / "splits.json"

    if splits_file.exists() and not args.force:
        with open(splits_file) as f:
            existing = json.load(f)
        print(f"[OK] data/splits.json 已存在：{len(existing['train'])} train, "
              f"{len(existing['test'])} test")
        print("     使用 --force 强制重新生成")
        return

    from mica.benchmark.swebench_interface import SWEBenchLite

    bench = SWEBenchLite(
        data_dir=args.data_dir,
        splits_file=str(splits_file),
        train_size=args.train,
        test_size=args.test,
        random_seed=args.seed,
    )

    print(f"正在加载 SWE-Bench-Lite 任务（数据目录：{args.data_dir}）...")
    tasks = bench._load_tasks()

    if not tasks:
        print("[错误] 未能加载任务。请确认：")
        print("  1. 已安装 swebench：uv pip install swebench")
        print("  2. 或在 data/swebench_lite_tasks.json 中放置缓存数据")
        sys.exit(1)

    print(f"共加载 {len(tasks)} 个任务，按 seed={args.seed} 划分...")
    bench._ensure_splits()

    with open(splits_file) as f:
        splits = json.load(f)

    train_ids = splits["train"]
    test_ids = splits["test"]

    print(f"\n[成功] 已写入 {splits_file}")
    print(f"  训练集：{len(train_ids)} 个任务")
    print(f"  测试集：{len(test_ids)} 个任务")
    print(f"  随机种子：{args.seed}")
    print(f"\n前 5 个训练任务：")
    for tid in train_ids[:5]:
        print(f"  - {tid}")
    print(f"\n前 5 个测试任务：")
    for tid in test_ids[:5]:
        print(f"  - {tid}")


if __name__ == "__main__":
    main()
