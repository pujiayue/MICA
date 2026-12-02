"""
run_success_mi_analysis.py — T5: E57a 成功轨迹 MI 基准分析

流程：
  1. 从 E57a 结果目录收集所有 rewind_success=True 的 case（success pool）
  2. 对每个 case 的 error_step_index 处：
       a. 原始失败轨迹该步 → probe → "失败态 MI 信号"（红灯）
       b. rewind 成功轨迹同位置步 → probe → "成功态 MI 信号"（绿灯）
  3. 按 predicted_error_type 聚合，计算每类型的健康/异常 MI 信号范围
  4. 调用 LLM 生成双向 Skills（防错型 + 最佳实践型），合并到 Skills 库
  5. 输出到 data/evaluation/success_mi_baselines_TIMESTAMP/

用法：
  uv run python scripts/run_success_mi_analysis.py
  uv run python scripts/run_success_mi_analysis.py --limit 20 --skip-llm
  uv run python scripts/run_success_mi_analysis.py \\
      --result-dirs data/evaluation/ca_rewind_e57a_sweb_full_* \\
      --output-dir data/evaluation/success_mi_baselines_custom
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
              "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mica.success_mi")

# ─── LLM Prompt for Best-Practice Skill Synthesis ─────────────────────────────

BEST_PRACTICE_SYSTEM = """\
You are a meta-skill engineer for a software agent system. You analyse cases where a
Critical Agent (CA) diagnosed a failure and guided an Act Agent to succeed (rewind success).

Your task: given MI probe data from BOTH the original failed step AND the corrected
successful step, synthesize 1-2 "best practice" Skills that:
  1. Describe what healthy MI signals look like when an agent is on the correct path
  2. Tell the agent what behavioral pattern distinguishes success from failure
  3. Provide actionable prevention guidance

Each skill object must have exactly these keys:
  "name": snake_case preventive skill name (e.g., "maintain_goal_focus_attention_check")
  "document": 2-3 sentences — WHEN to apply, WHAT class of error it prevents, WHY
  "content": a string with exactly 4 sections:

    ## When to apply
    [Observable behavioral and MI signal triggers — when should the agent self-check]

    ## Steps
    [Concrete preventive actions to maintain healthy MI signals and avoid drift]

    ## MI signal indicators
    [Healthy ranges: logits_entropy, top1_prob from SUCCESS trajectories;
     Warning ranges: same metrics from FAILURE trajectories.
     Format: metric_name: healthy=[X-Y], warning=[A-B]]

    ## MI insight
    [1-2 sentences on WHY the contrast between healthy/unhealthy signals matters mechanistically]

  "actions": list of 2-4 concrete action strings (present tense, imperative)
  "gotchas": list of 1-2 common mistakes to avoid

Output a JSON array of skill objects.\
"""

BEST_PRACTICE_USER_TEMPLATE = """\
Error type: {error_type}
Number of success-failure pairs: {n_cases}

Aggregated MI signals for this error type:
--- UNHEALTHY (original failure step) ---
{unhealthy_signals}

--- HEALTHY (rewind success step) ---
{healthy_signals}

Representative cases (task_id | locate_reason | ca_feedback | success_step_action):
{cases_block}

Generate 1-2 best-practice Skills for error type '{error_type}'.
Output JSON array only.\
"""

# ─── Data loading ──────────────────────────────────────────────────────────────

DEFAULT_RESULT_DIRS = [
    "data/evaluation/ca_rewind_e57a_sweb_full_20260609_113723",
    "data/evaluation/ca_rewind_e57a_sweb_full_20260609_105831",
    "data/evaluation/ca_rewind_e57a_sweb_full_20260609_035929",
    "data/evaluation/ca_rewind_e57a_hicondenser_cleanmem_20260607_141411",
]


def load_success_pool(result_dirs: list[str]) -> list[dict]:
    """Collect unique success cases with traj paths from E57a result dirs."""
    seen_tasks: set[str] = set()
    pool: list[dict] = []

    for d in result_dirs:
        results_path = os.path.join(d, "results.jsonl")
        if not os.path.exists(results_path):
            logger.warning("results.jsonl not found in %s — skipping", d)
            continue

        with open(results_path) as f:
            for line in f:
                obj = json.loads(line)
                tid = obj["task_id"]
                if tid in seen_tasks:
                    continue
                if not obj.get("final_success"):
                    continue

                # Find winning rewind round
                rewind_path = None
                for rnd in obj.get("rounds", []):
                    if rnd.get("rewind_success"):
                        rp = rnd.get("new_trajectory_path", "")
                        if rp and os.path.exists(rp):
                            rewind_path = rp
                            ca_feedback = rnd.get("ca_feedback", "")
                            break

                # Find original failed trajectory
                orig_matches = glob.glob(
                    f"data/trajectories/train/{tid}_*.jsonl"
                )
                if not orig_matches or not rewind_path:
                    continue

                seen_tasks.add(tid)
                pool.append({
                    "task_id": tid,
                    "trajectory_id": obj["trajectory_id"],
                    "error_step_index": obj["error_step_index"],
                    "error_step_id": obj["error_step_id"],
                    "predicted_error_type": obj.get("predicted_error_type") or "unknown",
                    "locate_reason": (obj.get("locate_reason") or "")[:400],
                    "ca_feedback": (ca_feedback or "")[:600],
                    "orig_traj_path": orig_matches[0],
                    "rewind_traj_path": rewind_path,
                })

    logger.info("Loaded %d unique success cases", len(pool))
    return pool


# ─── Probe execution ───────────────────────────────────────────────────────────

def build_probe_registry(config: dict) -> Any:
    """Build probe registry with available probes."""
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.probes.logits_probe import LogitsEntropyProbe
    from mica.probes.attention_probe import AttentionProbe
    from mica.probes.hidden_state_probe import HiddenStateProbe

    ca_cfg = config["llm"]["critical_agent"]
    probes_cfg = config.get("probes", {})
    hook_dir = probes_cfg.get("hook_dir", "/tmp/mica_hooks")
    model_name = ca_cfg.get("model", "Qwen3.6-35B-A3B")

    registry = ProbeToolRegistry()

    # LogitsEntropyProbe: always available (uses vLLM API directly)
    lp = LogitsEntropyProbe(
        hook_dir=hook_dir,
        model_name=model_name,
        config={
            "base_url": ca_cfg["base_url"],
            "api_key": ca_cfg["api_key"],
            "served_model_name": model_name,
        },
    )
    registry.register(lp)

    # AttentionProbe and HiddenStateProbe: fall back to API approx if Hook servers down
    for ProbeClass, url_key in [
        (AttentionProbe, "attn_hook_server_url"),
        (HiddenStateProbe, "hs_hook_server_url"),
    ]:
        try:
            p = ProbeClass(
                hook_dir=hook_dir,
                model_name=model_name,
                config={
                    "hook_server_url": probes_cfg.get(url_key, ""),
                    "base_url": ca_cfg["base_url"],
                    "api_key": ca_cfg["api_key"],
                    "served_model_name": model_name,
                },
            )
            registry.register(p)
        except Exception as e:
            logger.warning("Could not register %s: %s", ProbeClass.__name__, e)

    probes_available = [t["function"]["name"] for t in registry.get_tool_definitions()]
    logger.info("Probes registered: %s", probes_available)
    return registry


def run_probes_on_step(
    registry: Any,
    traj_path: str,
    step_index: int,
) -> dict[str, Any]:
    """Run all registered probes on the step at step_index in traj_path."""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    try:
        _, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        return {"_error": f"load failed: {e}"}

    target_step = next((s for s in steps if s.step_index == step_index), None)
    if target_step is None:
        # Fallback: use the first step available (rewind traj may start at error_step_index)
        target_step = min(steps, key=lambda s: s.step_index, default=None)
    if target_step is None:
        return {"_error": "no steps found"}

    probe_names = [t["function"]["name"] for t in registry.get_tool_definitions()]
    results: dict[str, Any] = {"step_index": target_step.step_index}

    for probe_name in probe_names:
        try:
            result = registry.call(probe_name, target_step.step_id, traj_path)
            results[probe_name] = result.metrics
        except Exception as e:
            logger.warning("Probe %s failed on %s step %d: %s",
                           probe_name, traj_path, step_index, e)
            results[probe_name] = {"_error": str(e)}

    return results


def probe_one_case(case: dict, registry: Any) -> dict:
    """Run probes on both fail and success steps for one case."""
    task_id = case["task_id"]
    err_idx = case["error_step_index"]

    logger.info("Probing %s (error_step=%d) ...", task_id, err_idx)

    fail_probes = run_probes_on_step(registry, case["orig_traj_path"], err_idx)
    success_probes = run_probes_on_step(registry, case["rewind_traj_path"], err_idx)

    return {
        "task_id": task_id,
        "predicted_error_type": case["predicted_error_type"],
        "error_step_index": err_idx,
        "locate_reason": case["locate_reason"],
        "ca_feedback": case["ca_feedback"],
        "fail_probes": fail_probes,
        "success_probes": success_probes,
    }


# ─── Baseline computation ──────────────────────────────────────────────────────

_SCALAR_METRICS = [
    "logits_entropy", "top1_prob", "top5_prob",
    "goal_attention_ratio", "entropy",
    "anomaly_score", "effective_rank_proxy",
]


def _extract_scalars(probe_dict: dict) -> dict[str, float]:
    """Flatten nested probe results to a flat dict of scalar metrics."""
    out: dict[str, float] = {}
    for probe_name, metrics in probe_dict.items():
        if not isinstance(metrics, dict):
            continue
        for k, v in metrics.items():
            if k.startswith("_"):
                continue
            if isinstance(v, (int, float)):
                # Use the most specific name (metric name beats probe prefix)
                short_k = k if k in _SCALAR_METRICS else f"{probe_name}.{k}"
                if k in _SCALAR_METRICS:
                    short_k = k
                out[short_k] = float(v)
    return out


def compute_baselines(raw_results: list[dict]) -> dict[str, dict]:
    """Aggregate probe results by error_type → healthy/unhealthy signal ranges."""
    from_fail: dict[str, list[dict]] = defaultdict(list)
    from_success: dict[str, list[dict]] = defaultdict(list)

    for r in raw_results:
        et = r["predicted_error_type"]
        fail_s = _extract_scalars(r["fail_probes"])
        succ_s = _extract_scalars(r["success_probes"])
        if fail_s:
            from_fail[et].append(fail_s)
        if succ_s:
            from_success[et].append(succ_s)

    baselines: dict[str, dict] = {}
    all_types = set(from_fail) | set(from_success)

    for et in all_types:
        fail_vals = from_fail.get(et, [])
        succ_vals = from_success.get(et, [])

        def _agg(val_list: list[dict]) -> dict[str, dict]:
            if not val_list:
                return {}
            all_keys = set(k for v in val_list for k in v)
            result: dict[str, dict] = {}
            for k in all_keys:
                vals = [v[k] for v in val_list if k in v]
                if not vals:
                    continue
                result[k] = {
                    "n": len(vals),
                    "mean": round(statistics.mean(vals), 4),
                    "stdev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                    "min": round(min(vals), 4),
                    "max": round(max(vals), 4),
                    "median": round(statistics.median(vals), 4),
                }
            return result

        baselines[et] = {
            "n_fail": len(fail_vals),
            "n_success": len(succ_vals),
            "unhealthy": _agg(fail_vals),
            "healthy": _agg(succ_vals),
        }

    return baselines


def format_signal_summary(agg: dict[str, dict]) -> str:
    """Format aggregated signals as a readable string for LLM prompts."""
    if not agg:
        return "(no data)"
    lines = []
    for metric, stats in sorted(agg.items()):
        lines.append(
            f"  {metric}: mean={stats['mean']:.3f} ± {stats['stdev']:.3f} "
            f"[{stats['min']:.3f} – {stats['max']:.3f}]  (n={stats['n']})"
        )
    return "\n".join(lines)


# ─── LLM skill synthesis ───────────────────────────────────────────────────────

def synthesize_best_practice_skills(
    llm_client: Any,
    error_type: str,
    baselines: dict,
    cases: list[dict],
    max_cases: int = 8,
) -> list[dict]:
    """Call LLM to synthesize best-practice skills from success/fail MI contrast."""
    import re, json as _json

    unhealthy_summary = format_signal_summary(baselines.get("unhealthy", {}))
    healthy_summary = format_signal_summary(baselines.get("healthy", {}))

    sampled = cases[:max_cases]
    cases_block = ""
    for i, c in enumerate(sampled, 1):
        # Get action content from success step for concrete example
        success_action = c.get("success_step_action", "")
        cases_block += (
            f"Case {i} ({c['task_id']}):\n"
            f"  locate_reason: {c['locate_reason']}\n"
            f"  ca_feedback: {c['ca_feedback']}\n"
        )
        if success_action:
            cases_block += f"  success_step_action: {success_action[:200]}\n"
        cases_block += "\n"

    user_msg = BEST_PRACTICE_USER_TEMPLATE.format(
        error_type=error_type,
        n_cases=len(sampled),
        unhealthy_signals=unhealthy_summary,
        healthy_signals=healthy_summary,
        cases_block=cases_block.strip(),
    ) + "\n/no_think"

    messages = [
        {"role": "system", "content": BEST_PRACTICE_SYSTEM},
        {"role": "user", "content": user_msg},
    ]

    try:
        response = llm_client.chat.completions.create(
            model=llm_client._model,
            messages=messages,
            max_tokens=2048,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "[]"
        # Strip think blocks
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        raw = re.sub(r"```(?:json)?\s*([\s\S]*?)```", r"\1", raw).strip()
        parsed = _json.loads(raw)
        if isinstance(parsed, dict):
            # LLM may wrap in {"skills": [...]}
            for key in ("skills", "data", "result"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                parsed = [parsed]
        return parsed if isinstance(parsed, list) else []
    except Exception as e:
        logger.warning("LLM synthesis failed for %s: %s", error_type, e)
        return []


def build_skill_objects(raw_list: list[dict], error_type: str, source_tasks: list[str]) -> list[Any]:
    """Convert raw LLM output to CodingSkill objects."""
    from mica.skills.skill_model import CodingSkill, SkillMetadata

    skills = []
    for item in raw_list:
        if not isinstance(item, dict) or "name" not in item:
            continue
        try:
            skill = CodingSkill(
                name=str(item["name"]).strip()[:80],
                document=str(item.get("document", ""))[:600],
                content=str(item.get("content", ""))[:2000],
                actions=list(item.get("actions", [])),
                metadata=SkillMetadata(
                    skill_type="functional",
                    source_tasks=source_tasks[:10],
                    source_repo="",
                    source_benchmark="swebench_lite",
                    extraction_epoch=1,
                ),
                gotchas=list(item.get("gotchas", [])),
            )
            skill.metadata.__dict__["error_type_origin"] = error_type
            skill.metadata.__dict__["skill_variant"] = "best_practice"
            skills.append(skill)
        except Exception as e:
            logger.warning("Skill build failed: %s — %r", e, item.get("name"))
    return skills


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="T5: success trajectory MI analysis")
    ap.add_argument(
        "--result-dirs",
        nargs="*",
        default=None,
        help="E57a result directories (default: hardcoded list)",
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="Max number of success cases to probe (for testing)")
    ap.add_argument("--output-dir", default=None,
                    help="Output directory (default: auto-timestamped)")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel probe workers")
    ap.add_argument("--skip-llm", action="store_true",
                    help="Skip LLM skill synthesis (probe + baseline only)")
    ap.add_argument("--merge-into", default=None,
                    help="Merge synthesized skills into this library JSON")
    args = ap.parse_args()

    import yaml
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # ── Setup output dir ──
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"data/evaluation/success_mi_baselines_{ts}"
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Output dir: %s", output_dir)

    # ── Load success pool ──
    result_dirs = args.result_dirs or DEFAULT_RESULT_DIRS
    pool = load_success_pool(result_dirs)

    if args.limit:
        pool = pool[: args.limit]
        logger.info("Limited to %d cases", len(pool))

    if not pool:
        logger.error("No success cases found. Check --result-dirs.")
        sys.exit(1)

    # ── Build probe registry ──
    registry = build_probe_registry(config)

    # ── Run probes in parallel ──
    logger.info("Running probes on %d success cases (workers=%d) ...", len(pool), args.workers)
    raw_results: list[dict] = []
    failed_count = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(probe_one_case, case, registry): case for case in pool}
        for i, fut in enumerate(as_completed(futures), 1):
            case = futures[fut]
            try:
                result = fut.result()
                raw_results.append(result)
                elapsed = time.time() - t0
                eta = (elapsed / i) * (len(pool) - i)
                logger.info(
                    "[%d/%d] %s — done (ETA %.0fs)",
                    i, len(pool), case["task_id"][:40], eta,
                )
            except Exception as e:
                failed_count += 1
                logger.error("Failed probing %s: %s", case["task_id"], e)

    logger.info("Probing complete: %d ok, %d failed. Total %.1fs",
                len(raw_results), failed_count, time.time() - t0)

    # ── Save raw probe results ──
    raw_path = os.path.join(output_dir, "raw_probes.jsonl")
    with open(raw_path, "w") as f:
        for r in raw_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("Raw probe results → %s", raw_path)

    # ── Compute baselines ──
    baselines = compute_baselines(raw_results)
    baselines_path = os.path.join(output_dir, "baselines.json")
    with open(baselines_path, "w") as f:
        json.dump(baselines, f, indent=2, ensure_ascii=False)
    logger.info("Baselines → %s", baselines_path)

    # Print summary
    print("\n" + "=" * 60)
    print("MI SIGNAL BASELINES BY ERROR TYPE")
    print("=" * 60)
    for et, b in sorted(baselines.items()):
        print(f"\n[{et}] (fail={b['n_fail']}, success={b['n_success']})")
        for metric in _SCALAR_METRICS:
            h = b["healthy"].get(metric)
            u = b["unhealthy"].get(metric)
            if h or u:
                h_str = f"{h['mean']:.3f}±{h['stdev']:.3f}" if h else "—"
                u_str = f"{u['mean']:.3f}±{u['stdev']:.3f}" if u else "—"
                print(f"  {metric:30s}: healthy={h_str}  unhealthy={u_str}")

    if args.skip_llm:
        logger.info("--skip-llm: skipping skill synthesis")
        print(f"\nDone. Results: {output_dir}")
        return

    # ── LLM skill synthesis ──
    from openai import OpenAI
    llm_cfg = config["llm"]["critical_agent"]
    llm_client = OpenAI(base_url=llm_cfg["base_url"], api_key=llm_cfg["api_key"])
    llm_client._model = llm_cfg["model"]  # store for synthesize call

    # Group raw_results by error_type
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in raw_results:
        by_type[r["predicted_error_type"]].append(r)

    MIN_CLUSTER = 2
    all_new_skills = []

    for et, cases in sorted(by_type.items()):
        if len(cases) < MIN_CLUSTER:
            logger.info("Skipping %s: only %d case(s)", et, len(cases))
            continue

        logger.info("Synthesizing best-practice skills for %s (%d cases) ...", et, len(cases))
        bl = baselines.get(et, {})
        raw_skills = synthesize_best_practice_skills(llm_client, et, bl, cases)
        if not raw_skills:
            logger.warning("No skills synthesized for %s", et)
            continue

        source_tasks = [c["task_id"] for c in cases]
        skill_objects = build_skill_objects(raw_skills, et, source_tasks)
        logger.info("  → %d skills for %s", len(skill_objects), et)
        all_new_skills.extend(skill_objects)

    logger.info("Total new best-practice skills: %d", len(all_new_skills))

    # ── Save best-practice skills ──
    skills_data = [
        {
            "name": s.name,
            "document": s.document,
            "content": s.content,
            "actions": s.actions,
            "gotchas": s.gotchas,
            "metadata": s.metadata.__dict__,
        }
        for s in all_new_skills
    ]

    skills_path = os.path.join(output_dir, "skills_best_practice.json")
    with open(skills_path, "w") as f:
        json.dump(skills_data, f, indent=2, ensure_ascii=False)
    logger.info("Best-practice skills → %s", skills_path)

    # ── Optional merge into library ──
    if args.merge_into and all_new_skills:
        from mica.critical_agent.skill_manager import SkillManager
        from mica.skills.skill_evolution import SkillFilter, SkillMerger

        sm = SkillManager(library_path=args.merge_into)
        merged_count = 0
        for s in all_new_skills:
            try:
                sm.add(s.__dict__ if hasattr(s, "__dict__") else {
                    "name": s.name, "document": s.document,
                    "content": s.content, "actions": s.actions,
                })
                merged_count += 1
            except Exception as e:
                logger.warning("Merge failed for %s: %s", s.name, e)
        logger.info("Merged %d skills into %s", merged_count, args.merge_into)

    print("\n" + "=" * 60)
    print(f"T5 COMPLETE")
    print(f"  Probed cases    : {len(raw_results)}")
    print(f"  Error types     : {len(baselines)}")
    print(f"  New skills      : {len(all_new_skills)}")
    print(f"  Output dir      : {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
