"""
run_baseline_condenser_on.py — E_baseline_condenser_on：可信本地 baseline

核心修复（相对 E_official_baseline 0% 的问题）：
  - condenser_enabled=true：防止 32K context 在 ~24 步后 overflow 截断
  - temperature=0.7：官方推荐区间，稳定且有探索性
  - act_max_iterations=500：与当前正式baseline及全部反馈臂一致
  - skills=OFF：纯 baseline，不注入 MICA skills

E_official_baseline 失败根因：
  condenser=OFF + vLLM 32K context → ~24 步后 context overflow → 0% 成功率
  本实验通过 condenser=ON 解决该问题，是后续所有实验的标准 baseline。

Usage:
  python scripts/run_baseline_condenser_on.py --limit 100
  python scripts/run_baseline_condenser_on.py --limit 10   # smoke test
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
    p = argparse.ArgumentParser(description="E_baseline_condenser_on experiment")
    p.add_argument("--limit", type=int, default=100,
                   help="Max tasks to run (default: 100)")
    p.add_argument("--start", type=int, default=0, help="Start offset")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers")
    p.add_argument("--config", default="config_baseline_condenser_on.yaml")
    p.add_argument("--data-dir", default="data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = PROJECT_ROOT / "logs" / f"E_baseline_condenser_on_{ts}.log"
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
        "--act-max-iterations", "500",
    ]

    print(f"[E_baseline_condenser_on] Config  : {args.config}")
    print(f"[E_baseline_condenser_on] Tasks   : {args.limit} (start={args.start})")
    print(f"[E_baseline_condenser_on] Log     : {log_file}")
    print(f"[E_baseline_condenser_on] Cmd     : {' '.join(cmd)}")
    print()
    print("Key settings:")
    print("  temperature=0.7  top_p=0.95  top_k=20")
    print("  act_max_iterations=500  condenser=ON(max_size=30)  obs_max_chars=4000")
    print("  skills=OFF  success_metric=FAIL_TO_PASS pytest")
    print()

    t0 = time.time()
    with open(log_file, "w") as lf:
        lf.write(f"# E_baseline_condenser_on started at {ts}\n")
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
    print(f"\n[E_baseline_condenser_on] Finished in {elapsed/3600:.1f}h  (exit={proc.returncode})")
    print(f"[E_baseline_condenser_on] Log: {log_file}")


if __name__ == "__main__":
    main()
