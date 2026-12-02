"""
run_mi_doclib_v1.py — E_mi_doclib_v1：gene_e28 + condenser=ON + MI Doc Library

实验设计：
  - 继承 E_baseline_condenser_on 的所有 condenser/temp/iter 设置（已修复 context overflow）
  - 叠加 gene_e28（11个纯CA衍生Gene skills，E28实验最优库）
  - 新增 MI Doc Library 集成：对每个任务自动推断预期失败类型，
    注入对应 MI Doc 的触发条件作为额外 system prompt 指引
  - 目标：超过 28%（E_baseline_condenser_on 真实 baseline）

vs E_baseline_condenser_on（28%）：
  + gene_e28 skills 注入
  + MI Doc Library failure-type hint 注入

vs E28（旧实验，18%）：
  + condenser=ON（解决了 E28 时的 context overflow）
  + 100 任务（E28 是 50 任务）

Usage:
  python scripts/run_mi_doclib_v1.py --limit 100
  python scripts/run_mi_doclib_v1.py --limit 10   # smoke test
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E_mi_doclib_v1 experiment")
    p.add_argument("--limit", type=int, default=100, help="Max tasks (default: 100)")
    p.add_argument("--start", type=int, default=0, help="Start offset")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers")
    p.add_argument("--config", default="config_mi_doclib_v1.yaml")
    p.add_argument("--data-dir", default="data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = PROJECT_ROOT / "logs" / f"E_mi_doclib_v1_{ts}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "scripts/eval_with_skills.py",
        "--mode", "mi_doclib_v1",
        "--config", args.config,
        "--limit", str(args.limit),
        "--start", str(args.start),
        "--workers", str(args.workers),
        "--data-dir", args.data_dir,
        "--no-skip-existing",
        "--benchmark", "swebench_lite",
    ]

    print(f"[E_mi_doclib_v1] Config   : {args.config}")
    print(f"[E_mi_doclib_v1] Tasks    : {args.limit} (start={args.start})")
    print(f"[E_mi_doclib_v1] Log      : {log_file}")
    print(f"[E_mi_doclib_v1] Cmd      : {' '.join(cmd)}")
    print()
    print("Key settings vs E_baseline_condenser_on:")
    print("  + gene_e28 skills (11 CA-only genes, library_e28.json)")
    print("  + MI Doc Library auto error-type inference + hint injection")
    print("  = condenser=ON + skills=ON + MI Doc Library")
    print()
    print("Baseline (E_baseline_condenser_on): 28/100 = 28%")
    print("Target   (E_mi_doclib_v1):          >28%")
    print()

    t0 = time.time()
    with open(log_file, "w") as lf:
        lf.write(f"# E_mi_doclib_v1 started at {ts}\n")
        lf.write(f"# cmd: {' '.join(cmd)}\n\n")
        lf.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=PROJECT_ROOT,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()

        proc.wait()

    elapsed = time.time() - t0
    print(f"\n[E_mi_doclib_v1] Finished in {elapsed/3600:.1f}h  (exit={proc.returncode})")
    print(f"[E_mi_doclib_v1] Log: {log_file}")


if __name__ == "__main__":
    main()
