"""
extract_repo_skills.py — 从指定 repo 的成功训练轨迹提取 skills，合并进现有 library。

用法：
  python scripts/extract_repo_skills.py --repo django
  python scripts/extract_repo_skills.py --repo django --epochs 2 --force-merge
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pv in ("all_proxy", "ALL_PROXY"):
    os.environ.pop(_pv, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("extract_repo_skills")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--repo", required=True, help="Repo prefix to filter (e.g. django)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--force-merge", action="store_true",
                   help="Merge extracted skills into existing library.json")
    args = p.parse_args()

    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    cfg = load_config(args.config)
    se_cfg = cfg["skills_evolution"]

    from mica.skills.trajectory_adapter import load_trajectory_file
    from mica.skills.evolution_pipeline import SkillEvolutionPipeline
    from mica.skills.skill_model import SkillLibrary, CodingSkill

    # ── 1. Collect repo-specific successful trajectories ─────────────────────
    traj_dir = Path(cfg["data"]["trajectories_dir"]) / "train"
    repo_trajs = []
    for p_ in sorted(traj_dir.glob("*.jsonl")):
        if not p_.stem.startswith(args.repo):
            continue
        t = load_trajectory_file(p_)
        if t is not None and t.get("reward") == 1.0:
            repo_trajs.append(t)

    logger.info(
        "Found %d successful %s trajectories (reward=1.0)", len(repo_trajs), args.repo
    )
    if not repo_trajs:
        logger.error("No successful trajectories for repo '%s'. Exiting.", args.repo)
        sys.exit(1)

    # Write them to a temp dir for the pipeline
    import tempfile
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mica_{args.repo}_trajs_"))
    for t in repo_trajs:
        p_ = tmp_dir / f"{t['task_id']}_{t['trajectory_id'][:8]}.jsonl"
        # Reconstruct minimal JSONL format (meta + steps)
        records = []
        meta = {
            "record_type": "meta",
            "trajectory_id": t["trajectory_id"],
            "task_id": t["task_id"],
            "task_description": t["user_task"],
            "benchmark": t["metadata"].get("benchmark", "swe_bench"),
            "model": t["metadata"].get("model", ""),
            "success": None,
        }
        records.append(json.dumps(meta))
        for step in t.get("task_history", []):
            records.append(json.dumps({
                "record_type": "step",
                "step_index": step.get("step_index", 0),
                "action_type": step.get("action_type", ""),
                "action_content": step.get("content", ""),
                "observation": step.get("observation", ""),
                "raw_llm_output": step.get("raw_llm_output", ""),
            }))
        records.append(json.dumps({
            "record_type": "finish",
            "success": True,
            "total_steps": len(t.get("task_history", [])),
        }))
        p_.write_text("\n".join(records))

    logger.info("Wrote %d trajectory files to %s", len(repo_trajs), tmp_dir)

    # ── 2. Run SkillEvolutionPipeline on repo subset ──────────────────────────
    new_lib_path = f"data/skills/{args.repo}_skills.json"
    pipeline = SkillEvolutionPipeline.create(
        mock=False,
        llm_model=se_cfg["llm_model"],
        llm_base_url=se_cfg["llm_base_url"],
        llm_api_key=se_cfg.get("llm_api_key"),
        embed_model=se_cfg["embedding_model"],
    )
    new_lib = pipeline.run(
        traj_dir=str(tmp_dir),
        output_path=new_lib_path,
        num_epochs=args.epochs,
    )
    logger.info(
        "Extracted %d new skills from %s trajectories → %s",
        len(new_lib), args.repo, new_lib_path,
    )

    # ── 3. Merge into main library ────────────────────────────────────────────
    main_path = se_cfg["library_path"]
    main_lib = SkillLibrary.load(main_path) if Path(main_path).exists() else SkillLibrary()
    before = len(main_lib)

    if args.force_merge:
        main_lib.merge(new_lib.get_all())
        main_lib.save(main_path)
        logger.info(
            "Merged into main library: %d → %d skills (+%d) saved to %s",
            before, len(main_lib), len(main_lib) - before, main_path,
        )
    else:
        logger.info(
            "Dry run (no --force-merge). %d new skills in %s. "
            "Run with --force-merge to merge into %s",
            len(new_lib), new_lib_path, main_path,
        )

    # Print new skills summary
    print(f"\n{'='*60}")
    print(f"New {args.repo} skills ({len(new_lib)} total):")
    print("="*60)
    for s in new_lib.get_all():
        print(f"  {s.name}")
        print(f"    {s.document[:100]}")
    print("="*60)


if __name__ == "__main__":
    main()
