"""
run_official_baseline.py — E_official_baseline: 官方对标实验

复现 Qwen3.6-35B-A3B 官方 SWE-bench-Verified 设置（尽可能一致）：
  - temperature=1.0, top_p=0.95（官方 SWE-bench 参数）
  - act_max_iterations=500（当前正式终态预算）
  - condenser_enabled=false（官方用 200K 原生上下文，不压缩）
  - obs_max_chars=8000（大观测窗口）
  - skills_evolution.enabled=false（纯 baseline，无 MICA skill 注入）
  - 成功判定：FAIL_TO_PASS 测试真实通过（非 FINISHED 自声明）

官方参考：https://huggingface.co/Qwen/Qwen3.6-35B-A3B
  "Internal agent scaffold (bash+file-edit); temp=1.0, top_p=0.95, 200K context"
  SWE-bench Verified: 73.4%（官方内部 scaffold）

注意：我们用 OpenHands SDK（非官方内部 scaffold），因此结果仍不完全可比，
但超参和评估方式已尽可能对齐。

Usage:
  python scripts/run_official_baseline.py --limit 100
  python scripts/run_official_baseline.py --limit 300  # full test set
  python scripts/run_official_baseline.py --limit 10   # quick smoke test
"""
from __future__ import annotations

import argparse
import json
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
    p = argparse.ArgumentParser(description="Official-matching baseline experiment")
    p.add_argument("--limit", type=int, default=100,
                   help="Max tasks to run (default: 100; use 300 for full test set)")
    p.add_argument("--start", type=int, default=0, help="Start offset")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (default: 1)")
    p.add_argument("--config", default="config_official_baseline.yaml",
                   help="Config file (default: config_official_baseline.yaml)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--act-max-iterations", type=int, default=500,
                   help="Act budget (formal default: 500)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = PROJECT_ROOT / "logs" / f"E_official_baseline_{ts}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "scripts/eval_with_skills.py",
        "--mode", "baseline",
        "--config", args.config,
        "--limit", str(args.limit),
        "--start", str(args.start),
        "--workers", str(args.workers),
        "--data-dir", args.data_dir,
        "--no-skip-existing",
        "--benchmark", "swebench_lite",
    ]
    cmd += ["--act-max-iterations", str(args.act_max_iterations)]

    print(f"[E_official_baseline] Config : {args.config}")
    print(f"[E_official_baseline] Tasks  : {args.limit} (start={args.start})")
    print(f"[E_official_baseline] Log    : {log_file}")
    print(f"[E_official_baseline] Cmd    : {' '.join(cmd)}")
    print()
    print("Key settings (official-matching):")
    print("  temperature=1.0  top_p=0.95  top_k=<none>")
    print("  act_max_iterations=500  condenser=OFF  obs_max_chars=8000")
    print("  success_metric=FAIL_TO_PASS tests (real pytest, not FINISHED self-declaration)")
    print()

    t0 = time.time()
    with open(log_file, "w") as lf:
        lf.write(f"# E_official_baseline started at {ts}\n")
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
    print(f"\n[E_official_baseline] Finished in {elapsed/3600:.1f}h  (exit={proc.returncode})")
    print(f"[E_official_baseline] Log: {log_file}")


if __name__ == "__main__":
    main()
