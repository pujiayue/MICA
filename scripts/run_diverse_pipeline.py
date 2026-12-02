"""run_diverse_pipeline.py — 多 benchmark 训练数据扩充管道

完整流程：
  Phase A (可选): 在 τ-bench / InterCode-Bash 上运行 Act Agent 收集轨迹
  Phase B       : 对失败轨迹进行 error_type 标注（基于启发规则，无需 replay）
  Phase C       : 合并新标注 + 已有 SWE-Bench 标注 → combined_labeled.jsonl
  Phase D       : 用合并数据重建 Skills 库（调用 run_full_pipeline.py stage 2）

用法:
  # 只标注 + 重建（已有轨迹时）
  uv run python scripts/run_diverse_pipeline.py --skip-collect

  # 完整流程（先收集再标注再重建）
  uv run python scripts/run_diverse_pipeline.py --benchmarks tau_bench_airline intercode_bash

  # mock 模式调试（不调用 vLLM）
  uv run python scripts/run_diverse_pipeline.py --skip-collect --mock

  # 只重建 Skills 库（跳过标注，使用已有 combined_labeled.jsonl）
  uv run python scripts/run_diverse_pipeline.py --skip-collect --skip-label
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_diverse_pipeline")

# ── error_type 启发规则 ──────────────────────────────────────────────────────

_TOOL_VERBS = {"search", "book", "cancel", "update", "get", "list", "reserve",
               "pay", "check", "find", "query", "run", "execute", "bash"}


def classify_error_type_heuristic(
    steps: list[dict],
    expected_actions: list[str] | None = None,
    gold_cmd: str | None = None,
) -> str:
    """
    轻量级 error_type 分类（无需 LLM）。

    规则优先级：
    1. 步骤数为 0 或只有 think → incomplete_plan
    2. τ-bench: 工具名完全不重叠 → wrong_tool_call
    3. InterCode: bash 命令与 gold 主命令不同 → wrong_tool_call / wrong_file / hallucination
    4. 高置信度胡编内容（没有任何工具调用）→ hallucination
    5. 有工具调用但参数/路径错 → wrong_file
    6. 默认 → wrong_tool_call
    """
    if not steps:
        return "incomplete_plan"

    action_types = [s.get("action_type", "").lower() for s in steps]
    action_contents = [s.get("action_content", "") for s in steps]
    has_any_tool = any(
        any(v in t for v in _TOOL_VERBS) for t in action_types
    )

    # 几乎没有实际操作
    if len(steps) <= 2 and not has_any_tool:
        return "incomplete_plan"

    # τ-bench 专项：检查期望工具是否出现
    if expected_actions:
        called = " ".join(action_types + action_contents).lower()
        hit = sum(1 for a in expected_actions if a.lower() in called)
        if hit == 0:
            return "wrong_tool_call" if has_any_tool else "hallucination"
        if hit < len(expected_actions) * 0.5:
            return "incomplete_plan"
        return "wrong_tool_call"

    # InterCode 专项：比较主命令
    if gold_cmd:
        gold_main = gold_cmd.strip().split()[0] if gold_cmd.strip() else ""
        last_cmd = ""
        for s in reversed(steps):
            content = s.get("action_content", "").strip()
            if content:
                last_cmd = content.split()[0] if content.split() else ""
                break
        if not last_cmd:
            return "incomplete_plan"
        if gold_main and last_cmd:
            if last_cmd == gold_main:
                # 同命令但参数/路径不同 → wrong_file
                last_full = ""
                for s in reversed(steps):
                    c = s.get("action_content", "").strip()
                    if c:
                        last_full = c
                        break
                if last_full.strip() != gold_cmd.strip():
                    return "wrong_file"
            else:
                # 命令名不同（无论是真实命令还是捏造的）→ wrong_tool_call
                # 注：hallucination 在 InterCode 中难以靠命令名区分，统一归 wrong_tool_call
                return "wrong_tool_call"

    # 通用：没有工具调用
    if not has_any_tool:
        return "hallucination"

    return "wrong_tool_call"


# ── Phase A: 收集轨迹 ─────────────────────────────────────────────────────────

def phase_a_collect(cfg: dict, benchmarks: list[str], max_tasks: int) -> None:
    log.info("[Phase A] Collecting trajectories for: %s", benchmarks)
    from mica.act_agent.act_agent import ActAgent
    from mica.benchmark import InterCodeBash, TauBenchAirline

    bench_map = {
        "tau_bench_airline": TauBenchAirline(
            data_dir="data/tau_bench",
            splits_file="data/multi_splits.json",
        ),
        "intercode_bash": InterCodeBash(
            data_dir="data/intercode",
            splits_file="data/multi_splits.json",
        ),
    }

    act_cfg = {**cfg.get("llm", {}).get("act_agent", {}), **cfg}
    act_cfg.pop("llm", None)
    agent = ActAgent(act_cfg, trajectory_dir="data/trajectories")

    for bench_name in benchmarks:
        bench = bench_map.get(bench_name)
        if bench is None:
            log.warning("Unknown benchmark: %s, skipping", bench_name)
            continue

        tasks = bench.get_train_tasks()
        if max_tasks > 0:
            tasks = tasks[:max_tasks]

        log.info("[Phase A] %s: %d tasks", bench_name, len(tasks))
        for i, task in enumerate(tasks, 1):
            log.info("  [%d/%d] %s", i, len(tasks), task.task_id)
            try:
                result = agent.run(
                    task_id=task.task_id,
                    task_description=task.description,
                    benchmark=bench_name,
                    workspace=None,
                    split="train",
                )
                log.info("    success=%s steps=%d", result.success, result.total_steps)
            except Exception as exc:
                log.warning("    FAILED: %s", exc)


# ── Phase B: 标注失败轨迹 ─────────────────────────────────────────────────────

def _load_traj_steps(traj_path: Path) -> tuple[dict, list[dict]]:
    """Load meta + steps from a JSONL trajectory file.

    Handles both formats:
      - Lightweight collector: {"type": "meta"/"step", ...}
      - TrajectoryRecorder:    {"record_type": "meta"/"step", ...}
    """
    meta = {}
    steps = []
    with open(traj_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("type") or rec.get("record_type", "")
            if rtype == "meta":
                meta = rec
            elif rtype == "step":
                steps.append(rec)
    return meta, steps


def phase_b_label(
    benchmarks: list[str],
    traj_dir: Path,
    out_path: Path,
) -> list[dict]:
    """
    扫描 train/ 目录下属于新 benchmark 的轨迹，标注 error_type。
    已有 task_id 的记录会被跳过（幂等）。
    """
    from mica.benchmark import InterCodeBash, TauBenchAirline

    # 加载 benchmark 的任务元数据（用于 expected_actions / gold_cmd）
    bench_meta: dict[str, dict[str, dict]] = {}
    if "tau_bench_airline" in benchmarks:
        b = TauBenchAirline("data/tau_bench", "data/multi_splits.json")
        bench_meta["tau_bench_airline"] = {t.task_id: t.metadata for t in b.get_train_tasks()}
    if "intercode_bash" in benchmarks:
        b2 = InterCodeBash("data/intercode", "data/multi_splits.json")
        bench_meta["intercode_bash"] = {t.task_id: t.metadata for t in b2.get_train_tasks()}

    # 已标注的 task_id（幂等）
    existing_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                existing_ids.add(json.loads(line).get("task_id", ""))

    new_records: list[dict] = []
    train_dir = traj_dir / "train"
    if not train_dir.exists():
        log.warning("[Phase B] train trajectory dir not found: %s", train_dir)
        return new_records

    for traj_file in sorted(train_dir.glob("*.jsonl")):
        meta, steps = _load_traj_steps(traj_file)

        task_id = meta.get("task_id", "")
        benchmark = meta.get("benchmark", "")
        traj_id = meta.get("trajectory_id", "")
        success = meta.get("success", True)

        # 只处理属于新 benchmark 的失败轨迹
        if benchmark not in benchmarks:
            continue
        if success:
            continue
        if task_id in existing_ids:
            log.debug("[Phase B] skip existing: %s", task_id)
            continue

        # 构建用于启发规则的参数
        task_meta = bench_meta.get(benchmark, {}).get(task_id, {})
        expected_actions = None
        gold_cmd = None

        if benchmark == "tau_bench_airline":
            expected_actions = [a["name"] for a in task_meta.get("actions", [])]
        elif benchmark == "intercode_bash":
            gold_cmd = task_meta.get("gold", "")

        # 找到最可能的错误步骤（最后一步有实质内容的 step）
        error_step_idx = len(steps)
        error_step_id = ""
        for j, s in enumerate(reversed(steps), 1):
            if s.get("action_content", "").strip():
                error_step_idx = len(steps) - j + 1
                error_step_id = s.get("step_id", "")
                break

        error_type = classify_error_type_heuristic(steps, expected_actions, gold_cmd)

        record = {
            "trajectory_id": traj_id,
            "task_id": task_id,
            "benchmark": benchmark,
            "error_step_id": error_step_id,
            "error_step_index": error_step_idx,
            "error_type": error_type,
            "exhausted": False,
            "rounds_used": 1,
        }
        new_records.append(record)
        existing_ids.add(task_id)

    log.info("[Phase B] New labeled failures: %d", len(new_records))

    if new_records:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a") as f:
            for r in new_records:
                f.write(json.dumps(r) + "\n")
        log.info("[Phase B] Appended to %s", out_path)

    return new_records


# ── Phase C: 合并标注数据 ─────────────────────────────────────────────────────

def phase_c_merge(
    swebench_labeled: Path,
    diverse_labeled: Path,
    combined_out: Path,
) -> int:
    """合并两个 labeled JSONL → combined_labeled.jsonl，返回总行数。"""
    combined_out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    seen_ids: set[str] = set()

    with open(combined_out, "w") as out:
        for src in [swebench_labeled, diverse_labeled]:
            if not src.exists():
                log.warning("[Phase C] file not found, skipping: %s", src)
                continue
            for line in src.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tid = rec.get("task_id", "")
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                out.write(line + "\n")
                total += 1

    log.info("[Phase C] Combined: %d records → %s", total, combined_out)
    return total


# ── Phase D: 重建 Skills 库 ──────────────────────────────────────────────────

def _load_traj_universal(traj_path: Path):
    """
    加载轨迹，同时兼容：
      - 轻量收集器格式: {"type": "meta"/"step", ...}
      - TrajectoryRecorder 格式: {"record_type": "meta"/"step", ...}

    返回 (task_description: str, steps: list[dict])
    steps 中每条记录保证有 action_content 字段。
    """
    meta_rec: dict = {}
    steps: list[dict] = []
    with open(traj_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("type") or rec.get("record_type", "")
            if rtype == "meta":
                meta_rec = rec
            elif rtype == "step":
                steps.append(rec)

    if not meta_rec:
        raise ValueError(f"No meta record found in {traj_path}")

    task_desc = (
        meta_rec.get("task_description")
        or meta_rec.get("task_desc", "")
    )
    return task_desc, steps


def phase_d_rebuild(cfg: dict, combined_labeled: Path, mock: bool, force: bool) -> None:
    """用合并后的 labeled 数据重建 Skills 库。"""
    from mica.skills.embedding_service import make_embedding_service
    from mica.skills.failure_bridge import FailureCase, FailureCaseCollector, SkillEvolver
    from mica.skills.llm_client import make_llm_client
    from mica.skills.skill_model import SkillLibrary

    lib_path = cfg["skills_evolution"]["library_path"]
    traj_dir = Path(cfg["data"]["trajectories_dir"]) / "train"

    if not Path(lib_path).exists() or force:
        log.info("[Phase D] library.json not found — run Stage 1 first via run_full_pipeline.py")
        return

    library = SkillLibrary.load(lib_path)
    log.info("[Phase D] Loaded existing library: %d skills", len(library))

    labeled = [
        json.loads(l)
        for l in combined_labeled.read_text().splitlines()
        if l.strip()
    ]
    log.info("[Phase D] Using %d labeled records from %s", len(labeled), combined_labeled)

    # 构建 traj_id_prefix → path 映射（递归扫描 train/ 目录）
    traj_map: dict[str, Path] = {}
    for p in traj_dir.glob("**/*.jsonl"):
        parts = p.stem.rsplit("_", 1)
        if len(parts) == 2:
            traj_map.setdefault(parts[1], p)

    collector = FailureCaseCollector(pool_size=max(500, len(labeled) + 50))
    missing = load_errors = 0

    for entry in labeled:
        if entry.get("exhausted"):
            continue
        traj_id = entry["trajectory_id"]
        prefix = traj_id.split("-")[0]
        traj_path = traj_map.get(prefix)
        if traj_path is None:
            missing += 1
            continue
        try:
            task_desc, steps = _load_traj_universal(traj_path)
        except Exception as exc:
            log.warning("Load failed %s: %s", traj_path, exc)
            load_errors += 1
            continue

        step_idx = (entry.get("error_step_index") or 0) - 1
        failed_action = None
        if 0 <= step_idx < len(steps):
            failed_action = steps[step_idx].get("action_content", "")[:300]

        collector.add(FailureCase(
            trajectory_id=entry["trajectory_id"],
            task_id=entry.get("task_id", entry["trajectory_id"]),
            task_description=(task_desc or "")[:500],
            error_step_id=entry.get("error_step_id"),
            error_type=entry.get("error_type"),
            failed_action=failed_action,
            epoch=1,
        ))

    log.info(
        "[Phase D] Failure cases: %d  (missing_traj=%d, load_err=%d)",
        len(collector), missing, load_errors,
    )

    llm = make_llm_client(
        mock=mock,
        model=cfg["skills_evolution"]["llm_model"],
        base_url=cfg["skills_evolution"]["llm_base_url"],
        api_key=cfg["skills_evolution"].get("llm_api_key"),
    )
    embed = make_embedding_service(mock=mock, model_name=cfg["skills_evolution"]["embedding_model"])
    evolver = SkillEvolver(llm, embed)

    t0 = time.time()
    evolved = evolver.evolve(library, collector, reward=0.0)
    elapsed = time.time() - t0

    # 保存到 library_diverse.json（不覆盖原始 library.json）
    out_path = str(Path(lib_path).parent / "library_diverse.json")
    evolved.save(out_path)
    log.info(
        "[Phase D] library: %d → %d skills in %.1fs → %s",
        len(library), len(evolved), elapsed, out_path,
    )


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MICA diverse benchmark training pipeline")
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--benchmarks", nargs="+",
        default=["tau_bench_airline", "intercode_bash"],
        choices=["tau_bench_airline", "intercode_bash"],
        help="Benchmarks to collect from (Phase A)",
    )
    p.add_argument("--max-tasks", type=int, default=50,
                   help="Max tasks per benchmark in Phase A (0 = all)")
    p.add_argument("--skip-collect", action="store_true",
                   help="Skip Phase A (use already-collected trajectories)")
    p.add_argument("--skip-label", action="store_true",
                   help="Skip Phase B+C (use existing combined_labeled.jsonl)")
    p.add_argument("--mock", action="store_true",
                   help="Use MockLLMClient for Phase D (no vLLM needed)")
    p.add_argument("--force", action="store_true",
                   help="Force rebuild even if library already exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    labeled_dir = Path(cfg["data"]["labeled_dir"])
    traj_dir = Path(cfg["data"]["trajectories_dir"])
    swebench_labeled = labeled_dir / "train_labeled.jsonl"
    diverse_labeled = labeled_dir / "diverse_labeled.jsonl"
    combined_labeled = labeled_dir / "combined_labeled.jsonl"

    t_total = time.time()

    # ── Phase A ──
    if not args.skip_collect:
        phase_a_collect(cfg, args.benchmarks, args.max_tasks)
    else:
        log.info("[Phase A] Skipped (--skip-collect)")

    # ── Phase B ──
    if not args.skip_label:
        phase_b_label(args.benchmarks, traj_dir, diverse_labeled)
    else:
        log.info("[Phase B] Skipped (--skip-label)")

    # ── Phase C ──
    if not args.skip_label:
        total = phase_c_merge(swebench_labeled, diverse_labeled, combined_labeled)
        if total == 0:
            log.warning("[Phase C] Combined file is empty — aborting Phase D")
            return
    else:
        if not combined_labeled.exists():
            log.warning("[Phase C] combined_labeled.jsonl not found — aborting Phase D")
            return
        log.info("[Phase C] Using existing combined_labeled.jsonl")

    # ── Phase D ──
    phase_d_rebuild(cfg, combined_labeled, mock=args.mock, force=args.force)

    elapsed = time.time() - t_total
    log.info("Done in %.1fs", elapsed)
    print("\n" + "=" * 60)
    print("Diverse Pipeline Complete")
    print("=" * 60)
    print(f"  Diverse labeled   : {diverse_labeled}")
    print(f"  Combined labeled  : {combined_labeled}")
    lib_path = str(Path(cfg["skills_evolution"]["library_path"]).parent / "library_diverse.json")
    print(f"  New skills library: {lib_path}")
    print(f"  Total time        : {elapsed:.1f}s")
    print("=" * 60)
    print()
    print("Next step — evaluate with diverse skills:")
    print("  uv run python scripts/eval_with_skills.py \\")
    print("    --mode diverse_skills --limit 50 --workers 4")


if __name__ == "__main__":
    main()
