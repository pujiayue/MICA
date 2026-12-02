"""
下载并解压 BIRD benchmark 数据集（官方格式，含 SQLite 数据库）。

BIRD 官方主页：https://bird-bench.github.io/
官方 GitHub：https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird

由于 BIRD 数据集需要通过 Google Drive 或官方链接下载，本脚本提供两种方式：
1. 自动下载（需要 gdown 或直接 URL 可访问）
2. 手动下载后解压（推荐）

手动下载步骤：
    1. 访问 https://bird-bench.github.io/ 申请/下载数据
    2. 下载 train.zip 和 dev.zip 到本项目根目录
    3. 运行此脚本：uv run python scripts/download_bird_data.py --extract-only

自动下载（如果 Google Drive 可访问）：
    uv run python scripts/download_bird_data.py

输出目录：data/bird/{train,dev}/
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# BIRD 官方 Google Drive IDs（截至 2024-06）
# 如更新，请从 https://bird-bench.github.io/ 获取最新链接
BIRD_GDRIVE = {
    "train": "1NyWo5e56-cELMPOCOO0GylIgByQnERaQ",   # train.zip (~4GB)
    "dev": "1dr6R6kBB6K7NVbN_FKcyWQkOQHT-MNCO",    # dev.zip (~1.3GB)
}


def try_gdown_install() -> bool:
    """尝试安装 gdown（Google Drive 下载工具）。"""
    try:
        import gdown  # noqa: F401
        return True
    except ImportError:
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "gdown"],
                check=True, capture_output=True,
            )
            import gdown  # noqa: F401
            return True
        except Exception:
            return False


def download_gdrive(file_id: str, dest: Path) -> bool:
    """通过 gdown 下载 Google Drive 文件。"""
    if not try_gdown_install():
        print("  [跳过] gdown 不可用，无法自动下载 Google Drive 文件")
        return False
    import gdown
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"  下载 {url} → {dest}")
    try:
        gdown.download(url, str(dest), quiet=False)
        return dest.exists()
    except Exception as e:
        print(f"  [错误] gdown 下载失败: {e}")
        return False


def extract_zip(zip_path: Path, dest_dir: Path, split: str) -> bool:
    """解压 zip 文件到目标目录。"""
    if not zip_path.exists():
        print(f"  [跳过] 未找到文件：{zip_path}")
        return False
    print(f"  解压 {zip_path} → {dest_dir / split}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)

    # 规范化目录结构为 data/bird/{split}/{split}.json + {split}_databases/
    raw_dirs = list(dest_dir.iterdir())
    print(f"  解压后内容: {[d.name for d in raw_dirs]}")
    return True


def validate_bird_data(bird_root: Path, split: str) -> dict:
    """验证 BIRD 数据完整性。"""
    split_file = bird_root / split / f"{split}.json"
    db_dir = bird_root / split / f"{split}_databases"

    result = {
        "split": split,
        "json_exists": split_file.exists(),
        "db_dir_exists": db_dir.exists(),
        "question_count": 0,
        "db_count": 0,
        "sqlite_count": 0,
    }

    if split_file.exists():
        with open(split_file, encoding="utf-8") as f:
            data = json.load(f)
        result["question_count"] = len(data)

    if db_dir.exists():
        result["db_count"] = sum(1 for d in db_dir.iterdir() if d.is_dir())
        result["sqlite_count"] = len(list(db_dir.rglob("*.sqlite")))

    return result


def main():
    parser = argparse.ArgumentParser(description="下载并验证 BIRD benchmark 数据")
    parser.add_argument("--data-dir", default="data", help="数据根目录")
    parser.add_argument("--extract-only", action="store_true",
                        help="只解压（不下载），需要手动将 train.zip/dev.zip 放在项目根目录")
    parser.add_argument("--validate-only", action="store_true",
                        help="只验证现有数据完整性")
    parser.add_argument("--splits", nargs="+", default=["train", "dev"],
                        choices=["train", "dev"])
    args = parser.parse_args()

    bird_root = Path(args.data_dir) / "bird"
    bird_root.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        print("=== BIRD 数据验证 ===")
        for split in args.splits:
            r = validate_bird_data(bird_root, split)
            status = "✅" if r["json_exists"] and r["sqlite_count"] > 0 else "❌"
            print(f"{status} {split}: {r['question_count']} 问题, {r['db_count']} 数据库, {r['sqlite_count']} SQLite")
        return

    for split in args.splits:
        print(f"\n--- 处理 {split} ---")
        zip_path = PROJECT_ROOT / f"{split}.zip"
        alt_zip = bird_root / f"{split}.zip"

        # 优先使用已有 zip
        if not zip_path.exists() and alt_zip.exists():
            zip_path = alt_zip

        if not args.extract_only and not zip_path.exists():
            print(f"  尝试从 Google Drive 下载 {split}.zip ...")
            zip_path = bird_root / f"{split}.zip"
            ok = download_gdrive(BIRD_GDRIVE[split], zip_path)
            if not ok:
                print(f"\n  ⚠️  无法自动下载 {split}.zip")
                print(f"  请手动下载：")
                print(f"    1. 访问 https://bird-bench.github.io/")
                print(f"    2. 下载 {split}.zip")
                print(f"    3. 放到 {PROJECT_ROOT / f'{split}.zip'}")
                print(f"    4. 重新运行: uv run python scripts/download_bird_data.py --extract-only")
                continue

        if zip_path.exists():
            extract_zip(zip_path, bird_root, split)
            # 删除 zip 节省空间（可选）
            # zip_path.unlink()
        else:
            print(f"  ⚠️  {split}.zip 不存在，跳过")
            continue

    print("\n=== 验证数据完整性 ===")
    all_ok = True
    for split in args.splits:
        r = validate_bird_data(bird_root, split)
        status = "✅" if r["json_exists"] and r["sqlite_count"] > 0 else "❌"
        print(f"{status} {split}: {r['question_count']} 问题, {r['db_count']} 数据库, {r['sqlite_count']} SQLite")
        if not (r["json_exists"] and r["sqlite_count"] > 0):
            all_ok = False

    if all_ok:
        print("\n✅ BIRD 数据准备完成！")
        print(f"   数据路径: {bird_root}")
        print(f"   使用方式: BIRDInterface(bird_root='{bird_root}')")
    else:
        print("\n❌ 数据不完整，请检查解压目录结构：")
        print(f"   {bird_root}/train/train.json")
        print(f"   {bird_root}/train/train_databases/{{db_id}}/{{db_id}}.sqlite")
        print(f"   {bird_root}/dev/dev.json")
        print(f"   {bird_root}/dev/dev_databases/{{db_id}}/{{db_id}}.sqlite")


if __name__ == "__main__":
    main()
