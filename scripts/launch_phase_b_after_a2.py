"""
launch_phase_b_after_a2.py — 等待 Phase A2 完成后自动生成 library_diverse.json 并启动 Phase B

流程：
  1. 轮询 Phase A2 results.jsonl，等待达到 --a2-total 条
  2. 运行 MetaHarness（--all-feedback --min-repos 2）生成 library_diverse.json
  3. 启动 T4-对比实验：MICA-train 200 tasks，library_diverse.json（与 T4 完全对齐）
  4. 启动 Phase B in-domain（phase_b_l3_swegym.py，SWE-Gym diverse_test）
  5. 启动 Phase B 泛化（phase_b_l3_preonly.py on SWE-bench-lite 300）

对比关系：
  T4（已完成）:  MICA-train 200, library_swegym_sanitized.json → 5.0%（baseline 7.0%，-2pp）
  T4-diverse:    MICA-train 200, library_diverse.json（方向1过滤）→ ?%
  Phase B-gen:   SWE-bench-lite 300, library_diverse.json → ?%

用法：
  nohup uv run python -u scripts/launch_phase_b_after_a2.py > logs/launch_phase_b.log 2>&1 &
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

for _var in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_var, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_ROOT = PROJECT_ROOT / "experiments" / "final_3layer"

A2_RESULTS_JSONL = (
    PROJECT_ROOT / "data" / "evaluation"
    / "ca_rewind_phase_a2_diverse_dryrun_20260620_073543"
    / "results.jsonl"
)
A2_TOTAL = 150
POLL_INTERVAL = 60  # seconds

LIBRARY_OUT = EXP_ROOT / "data" / "skills" / "library_diverse.json"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


def count_lines(path: Path) -> int:
    try:
        return sum(1 for _ in path.open())
    except Exception:
        return 0


def run(cmd: list[str], log_path: Path) -> subprocess.Popen:
    print(f"[launch] {' '.join(cmd)}")
    print(f"  → log: {log_path}")
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf)
    print(f"  PID: {proc.pid}")
    return proc


def wait_for_a2():
    print(f"[wait] Polling {A2_RESULTS_JSONL} every {POLL_INTERVAL}s ...")
    while True:
        n = count_lines(A2_RESULTS_JSONL)
        print(f"  Phase A2: {n}/{A2_TOTAL} tasks complete")
        if n >= A2_TOTAL:
            print("[wait] Phase A2 DONE.")
            return
        time.sleep(POLL_INTERVAL)


def run_meta_harness():
    print("\n[MetaHarness] Generating library_diverse.json ...")
    LIBRARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "python", "scripts/run_meta_harness_generator.py",
        "--result-dirs", str(A2_RESULTS_JSONL.parent),
        "--output", str(LIBRARY_OUT.relative_to(PROJECT_ROOT)),
        "--all-feedback",
        "--min-repos", "2",
        "--min-cluster-size", "3",
    ]
    log = LOGS_DIR / "meta_harness_diverse.log"
    proc = run(cmd, log)
    ret = proc.wait()
    if ret != 0:
        print(f"[ERROR] MetaHarness exited with code {ret}. Check {log}")
        sys.exit(1)
    skill_count = 0
    if LIBRARY_OUT.exists():
        import json
        data = json.loads(LIBRARY_OUT.read_text())
        skills = data.get("skills", data) if isinstance(data, dict) else data
        skill_count = len(skills) if isinstance(skills, list) else 0
    print(f"[MetaHarness] Done. {skill_count} skills → {LIBRARY_OUT}")
    if skill_count == 0:
        print("[ERROR] library_diverse.json is empty — MetaHarness produced no skills.")
        sys.exit(1)


def launch_phase_b():
    print("\n[Phase B] Launching all comparison experiments ...")

    # ── T4-diverse：与 T4 完全对等的对比实验（相同任务集，不同 skills 库）──────
    # T4 原始：MICA-train 200, library_swegym_sanitized.json → 5.0%（baseline 7.0%）
    # T4-diverse：MICA-train 200, library_diverse.json（方向1过滤）→ ?%
    run(
        [
            "uv", "run", "python",
            str(EXP_ROOT / "scripts" / "phase_b_l3_preonly.py"),
            "--task-ids", str(PROJECT_ROOT / "data" / "multi_splits.json"),
            "--split-key", "swebench_lite.train",   # 与 T4 完全相同
            "--skills-lib", str(LIBRARY_OUT),
            "--tag", "diverse_mica_train",          # 区分 T4 的 mica_train_sanitized
            "--workers", "1",
        ],
        LOGS_DIR / "t4_diverse_mica_train.log",
    )

    # ── Phase B in-domain：SWE-Gym diverse_test（in-domain 验证）────────────
    run(
        [
            "uv", "run", "python",
            str(EXP_ROOT / "scripts" / "phase_b_l3_swegym.py"),
            "--skills-lib", str(LIBRARY_OUT),
            "--tag", "diverse_in_domain",
            "--workers", "1",
        ],
        LOGS_DIR / "phase_b_l3_swegym_indomain.log",
    )

    # ── Phase B 泛化：SWE-bench-lite 全量 300 tasks ──────────────────────────
    run(
        [
            "uv", "run", "python",
            str(EXP_ROOT / "scripts" / "phase_b_l3_preonly.py"),
            "--task-ids", str(PROJECT_ROOT / "data" / "multi_splits.json"),
            "--split-key", "swebench_lite.all",
            "--skills-lib", str(LIBRARY_OUT),
            "--tag", "diverse_generalization",
            "--workers", "1",
        ],
        LOGS_DIR / "phase_b_l3_diverse_generalization.log",
    )

    print("\n[launch_phase_b] 3 jobs started. Monitor with:")
    print("  tail -f logs/t4_diverse_mica_train.log           # T4-diverse 对比（主对比）")
    print("  tail -f logs/phase_b_l3_swegym_indomain.log      # in-domain 验证")
    print("  tail -f logs/phase_b_l3_diverse_generalization.log  # 全量泛化")


if __name__ == "__main__":
    print("=" * 60)
    print("launch_phase_b_after_a2.py — Auto Phase B Launcher")
    print("=" * 60)
    wait_for_a2()
    run_meta_harness()
    launch_phase_b()
