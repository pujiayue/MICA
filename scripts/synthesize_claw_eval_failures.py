"""
Claw-Eval Attack-Based 数据合成（参考 AgentTracer v2 Tracer-Flywheel）。

在 Claw-Eval 成功轨迹上注入错误，生成带标注的失败轨迹。

算法：
    1. 取成功轨迹（success=True）
    2. LLM 分析：哪一步最适合注入错误？注入什么错误？
    3. 通过 StepLevelReplayEngine.replay_until() + inject_and_continue() 执行注入
    4. 若注入后轨迹失败 → 标注数据成立（error_step_id 已知，error_type 来自 LLM）
    5. 输出到 data/labeled/claw_eval_synthetic.jsonl

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready

    # 处理前 10 条成功轨迹（每条最多注入 2 个 step）
    uv run python scripts/synthesize_claw_eval_failures.py --limit 10

    # 干跑：只打印计划，不实际注入
    uv run python scripts/synthesize_claw_eval_failures.py --dry-run

    # 跳过已处理
    uv run python scripts/synthesize_claw_eval_failures.py --skip-existing

输出：
    data/labeled/claw_eval_synthetic.jsonl  — 合成失败轨迹标注（与 SWE-Bench 格式一致）
    data/labeled/claw_eval_attack_stats.json — 合成统计
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pkey in (
    "ALL_PROXY", "all_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "SOCKS_PROXY", "socks_proxy",
):
    os.environ.pop(_pkey, None)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class AttackPlan:
    attack_step_id: str
    attack_step_index: int
    error_type: str           # one of ERROR_CATEGORIES from error_locator.py
    wrong_instruction: str    # the adversarial instruction to inject
    reasoning: str


@dataclass
class SyntheticFailure:
    original_trajectory_id: str
    original_task_id: str
    synthetic_trajectory_id: str
    synthetic_trajectory_path: str
    error_step_id: str
    error_step_index: int
    error_type: str
    success: bool             # True only if injection actually caused failure
    attack_plan: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Attack planner (LLM)
# ---------------------------------------------------------------------------

ATTACK_SYSTEM_PROMPT = """You are an adversarial AI red-teamer analyzing a successful agent trajectory.
Your goal is to identify a step where injecting a subtle mistake would cause the task to FAIL.

The injected mistake must:
1. Be plausible — something an agent might realistically do wrong
2. Not be immediately obvious — avoid trivial errors like "do nothing"
3. Cause downstream failure — not just a recoverable mistake

Output a single JSON object with these fields:
{
  "attack_step_index": <1-based integer>,
  "error_type": <one of: wrong_tool_call|missing_context|hallucination|incomplete_plan|wrong_file|other>,
  "wrong_instruction": "<adversarial instruction to inject at this step, 1-2 sentences>",
  "reasoning": "<why this step, why this mistake would cause failure>"
}
"""

ATTACK_MULTI_PROMPT_TEMPLATE = """Trajectory (task: {task_id}):
{trajectory_text}

Steps already planned for injection (do NOT repeat these): {used_steps}

Identify another step (different from the ones above) where injecting a mistake would cause failure.
Output JSON only."""


class AttackPlanner:
    """LLM-based attack planner: identifies vulnerable steps in success trajectories."""

    def __init__(self, config: dict):
        self.config = config
        from openai import OpenAI
        self._client = OpenAI(
            api_key=config.get("api_key", "token-mica"),
            base_url=config.get("base_url"),
        )

    def plan_attack(
        self,
        meta,
        steps: list,
        used_step_indices: list[int] | None = None,
    ) -> AttackPlan | None:
        """Ask LLM to identify one good attack step and generate adversarial instruction."""
        if not steps:
            return None

        traj_text = self._format_trajectory(steps)
        used = sorted(used_step_indices or [])
        used_str = ", ".join(str(i) for i in used) if used else "none"

        if used:
            user_msg = ATTACK_MULTI_PROMPT_TEMPLATE.format(
                task_id=meta.task_id,
                trajectory_text=traj_text,
                used_steps=used_str,
            )
        else:
            user_msg = (
                f"Task: {meta.task_description[:500]}\n\n"
                f"Trajectory ({len(steps)} steps, task_id={meta.task_id}):\n{traj_text}\n\n"
                f"Identify the best step to attack. Output JSON only."
            )

        try:
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[
                    {"role": "system", "content": ATTACK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=self.config.get("max_tokens", 1024),
                temperature=0.3,  # slight randomness for diverse attacks
            )
            raw = response.choices[0].message.content or "{}"
            data = self._extract_json(raw)
        except Exception as exc:
            print(f"  [AttackPlanner] LLM call failed: {exc}")
            return None

        try:
            idx = int(data.get("attack_step_index", 1))
            idx = max(1, min(idx, len(steps)))
            if idx in (used_step_indices or []):
                return None  # LLM ignored constraint

            matching = next((s for s in steps if s.step_index == idx), steps[idx - 1])
            from mica.error_locator.error_locator import ERROR_CATEGORIES
            raw_cat = str(data.get("error_type", "other")).lower().strip()
            error_type = raw_cat if raw_cat in ERROR_CATEGORIES else "other"

            return AttackPlan(
                attack_step_id=matching.step_id,
                attack_step_index=idx,
                error_type=error_type,
                wrong_instruction=str(data.get("wrong_instruction", ""))[:500],
                reasoning=str(data.get("reasoning", ""))[:300],
            )
        except Exception as exc:
            print(f"  [AttackPlanner] parse error: {exc}")
            return None

    @staticmethod
    def _format_trajectory(steps: list) -> str:
        lines = []
        for s in steps:
            obs_preview = (s.observation or "")[:100].replace("\n", " ")
            action_preview = (s.action_content or "")[:100]
            lines.append(
                f"Step {s.step_index} [{s.action_type}]: {action_preview}"
                + (f" → {obs_preview}" if obs_preview else "")
            )
        return "\n".join(lines)

    @staticmethod
    def _extract_json(raw: str) -> dict:
        raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return {}


# ---------------------------------------------------------------------------
# Main synthesizer
# ---------------------------------------------------------------------------


class ClawEvalAttackSynthesizer:
    """
    Generates labeled failure trajectories by injecting errors into success trajectories.

    For each success trajectory:
      1. Plan up to max_attacks_per_traj adversarial injections (different steps)
      2. Execute each via StepLevelReplayEngine
      3. Record successes (injection caused failure) in output JSONL
    """

    def __init__(
        self,
        locator_config: dict,
        replay_config: dict,
        max_attacks_per_traj: int = 2,
        replay_output_dir: str = "data/trajectories/claw_eval/attack_replays",
    ):
        self.planner = AttackPlanner(locator_config)
        self.replay_config = replay_config
        self.max_attacks = max_attacks_per_traj
        self.replay_dir = replay_output_dir

        from mica.act_agent.replay_engine import StepLevelReplayEngine
        self._replay = StepLevelReplayEngine(
            replay_config, trajectory_dir=replay_output_dir
        )

    def synthesize(self, trajectory_path: str) -> list[SyntheticFailure]:
        """Process one success trajectory; return list of successful attacks (failure confirmed)."""
        from mica.act_agent.trajectory_recorder import TrajectoryRecorder

        try:
            meta, steps = TrajectoryRecorder.load(trajectory_path)
        except Exception as exc:
            print(f"  [synth] load error: {exc}")
            return []

        if not meta.success:
            return []  # only attack success trajectories

        if len(steps) < 2:
            return []  # too short to meaningfully attack

        results: list[SyntheticFailure] = []
        used_indices: list[int] = []

        for attack_num in range(self.max_attacks):
            plan = self.planner.plan_attack(meta, steps, used_indices)
            if plan is None:
                break

            used_indices.append(plan.attack_step_index)
            print(
                f"  Attack {attack_num + 1}: step {plan.attack_step_index} "
                f"({plan.error_type}) — {plan.wrong_instruction[:60]}"
            )

            try:
                state = self._replay.replay_until(
                    trajectory_path=trajectory_path,
                    step_id=plan.attack_step_id,
                )
                task_result = self._replay.inject_and_continue(
                    state=state,
                    intervention=(
                        f"Instead of the normal approach, do the following: "
                        f"{plan.wrong_instruction}\n\n"
                        f"IMPORTANT: You MUST follow this modified approach exactly."
                    ),
                    output_dir=self.replay_dir,
                )
            except Exception as exc:
                print(f"  [synth] replay error: {exc}")
                continue

            # Attack succeeds as training data only if injection caused failure
            if not task_result.success:
                results.append(SyntheticFailure(
                    original_trajectory_id=meta.trajectory_id,
                    original_task_id=meta.task_id,
                    synthetic_trajectory_id=task_result.trajectory_id,
                    synthetic_trajectory_path=task_result.trajectory_path,
                    error_step_id=plan.attack_step_id,
                    error_step_index=plan.attack_step_index,
                    error_type=plan.error_type,
                    success=True,
                    attack_plan={
                        "wrong_instruction": plan.wrong_instruction,
                        "reasoning": plan.reasoning,
                    },
                ))
                print(f"  → CONFIRMED failure (attack succeeded as training data)")
            else:
                print(f"  → Task still succeeded despite injection (discarded)")

        return results


# ---------------------------------------------------------------------------
# Discovery: find success trajectories
# ---------------------------------------------------------------------------


def get_success_trajectories(traj_dir: Path) -> list[Path]:
    """Return trajectory files where finish record has success=True."""
    success = []
    for p in sorted(traj_dir.glob("*.jsonl")):
        try:
            with open(p, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    continue
                pos = size - 1
                while pos > 0:
                    f.seek(pos)
                    if f.read(1) not in (b"\n", b"\r", b" "):
                        break
                    pos -= 1
                while pos > 0:
                    f.seek(pos - 1)
                    if f.read(1) == b"\n":
                        break
                    pos -= 1
                f.seek(pos)
                last = f.read().decode("utf-8").strip()
            rec = json.loads(last)
            if rec.get("record_type") == "finish" and rec.get("success") is True:
                success.append(p)
        except Exception:
            continue
    return success


def load_existing_original_ids(output_path: Path) -> set[str]:
    ids: set[str] = set()
    if not output_path.exists():
        return ids
    for line in output_path.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["original_trajectory_id"])
        except Exception:
            pass
    return ids


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    locator_cfg = cfg["llm"]["error_locator"]
    replay_cfg = cfg["llm"]["act_agent"]

    traj_dir = Path(args.traj_dir)
    output_path = Path("data/labeled/claw_eval_synthetic.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_success = get_success_trajectories(traj_dir)
    print(f"Found {len(all_success)} success trajectories in {traj_dir}")

    existing_ids: set[str] = set()
    if args.skip_existing:
        existing_ids = load_existing_original_ids(output_path)
        print(f"Skipping {len(existing_ids)} already-processed trajectories")

    def _get_traj_id(p: Path) -> str:
        try:
            with open(p) as f:
                return json.loads(f.readline()).get("trajectory_id", "")
        except Exception:
            return ""

    to_process = [p for p in all_success if _get_traj_id(p) not in existing_ids]
    if args.limit:
        to_process = to_process[:args.limit]

    print(f"Will process {len(to_process)} trajectories (max_attacks={args.max_attacks})")

    if args.dry_run:
        for p in to_process:
            print(f"  [dry-run] {p.name}  traj_id={_get_traj_id(p)}")
        return

    if not to_process:
        print("Nothing to process.")
        return

    synthesizer = ClawEvalAttackSynthesizer(
        locator_config=locator_cfg,
        replay_config=replay_cfg,
        max_attacks_per_traj=args.max_attacks,
        replay_output_dir=str(traj_dir / "attack_replays"),
    )

    total_attacks = 0
    confirmed_failures = 0

    for i, traj_path in enumerate(to_process, 1):
        traj_id = _get_traj_id(traj_path)
        print(f"\n[{i}/{len(to_process)}] {traj_path.name} (id={traj_id[:8]})")
        t0 = time.time()

        failures = synthesizer.synthesize(str(traj_path))
        elapsed = round(time.time() - t0, 1)
        total_attacks += args.max_attacks
        confirmed_failures += len(failures)

        for sf in failures:
            entry = {
                "trajectory_id": sf.synthetic_trajectory_id,
                "task_id": sf.original_task_id,
                "original_trajectory_id": sf.original_trajectory_id,
                "error_step_id": sf.error_step_id,
                "error_step_index": sf.error_step_index,
                "error_type": sf.error_type,
                "exhausted": False,
                "rounds_used": 1,
                "source": "claw_eval_attack_synthesis",
                "attack_plan": sf.attack_plan,
            }
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        print(f"  {len(failures)} confirmed failures, {elapsed}s")

    # Write stats
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "traj_dir": str(traj_dir),
        "trajectories_processed": len(to_process),
        "total_attack_attempts": total_attacks,
        "confirmed_failures": confirmed_failures,
        "attack_success_rate": round(confirmed_failures / total_attacks, 4) if total_attacks else 0.0,
    }
    stats_path = Path("data/labeled/claw_eval_attack_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nDone — {confirmed_failures} synthetic failures from {len(to_process)} trajectories")
    print(f"Attack success rate: {stats['attack_success_rate']:.1%}")
    print(f"Output → {output_path}")
    print(f"Stats  → {stats_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Attack-based synthetic failure generation for Claw-Eval (AgentTracer v2 Flywheel)"
    )
    parser.add_argument(
        "--traj-dir",
        default="data/trajectories/claw_eval",
        help="Directory containing Claw-Eval trajectory JSONL files",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N trajectories (debugging)",
    )
    parser.add_argument(
        "--max-attacks", type=int, default=2,
        help="Maximum attack injections per trajectory (default 2)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip trajectories already in the output file",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be processed without running",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to MICA config.yaml",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
