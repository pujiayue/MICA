#!/usr/bin/env python3
"""
run_full_pipeline.py — End-to-end MICA skills pipeline on SWE-Bench trajectories.

Stages:
  1. SkillEvolutionPipeline   : extract skills from successful trajectories
                                → data/skills/library.json
  2. FailureDrivenEvolution   : build FailureCases → evolve library
     Two modes:
       --use-labeled (default) : load data/labeled/train_labeled.jsonl directly,
                                 skip re-running LocationLoop (fast, ~0 LLM calls)
       --run-locator           : run FailureDrivenEvolutionPipeline with skip_replay=True
                                 (one LLM call per trajectory, ~173 calls total)

Usage:
  python scripts/run_full_pipeline.py                         # both stages, fast mode
  python scripts/run_full_pipeline.py --stage 1               # only skill extraction
  python scripts/run_full_pipeline.py --stage 2               # only failure evolution
  python scripts/run_full_pipeline.py --run-locator           # stage 2 via LocationLoop
  python scripts/run_full_pipeline.py --mock                  # dry run, no vLLM
  python scripts/run_full_pipeline.py --max-traj 5            # limit per stage (debug)
  python scripts/run_full_pipeline.py --force                 # rebuild even if exists
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import yaml

# ── logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_full_pipeline")


# ── config ─────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── stage helpers ──────────────────────────────────────────────────────────────

def stage1_extract_skills(cfg: dict, args: argparse.Namespace):
    """Extract skills from successful trajectories → SkillLibrary."""
    from mica.skills.evolution_pipeline import SkillEvolutionPipeline
    from mica.skills.skill_model import SkillLibrary

    lib_path = args.library_path or cfg["skills_evolution"]["library_path"]
    traj_dir = Path(args.traj_dir or (Path(cfg["data"]["trajectories_dir"]) / "train"))
    ck_dir = args.checkpoint_dir

    if Path(lib_path).exists() and not args.force:
        logger.info(
            "[Stage 1] library.json already exists (%s) — loading. "
            "Use --force to rebuild.",
            lib_path,
        )
        lib = SkillLibrary.load(lib_path)
        logger.info("[Stage 1] Loaded %d existing skills.", len(lib))
        return lib

    logger.info("[Stage 1] Building skill library from %s", traj_dir)
    pipeline = SkillEvolutionPipeline.create(
        mock=args.mock,
        llm_model=args.llm_model or cfg["skills_evolution"]["llm_model"],
        llm_base_url=args.llm_base_url or cfg["skills_evolution"]["llm_base_url"],
        llm_api_key=args.llm_api_key or cfg["skills_evolution"].get("llm_api_key"),
        embed_model=cfg["skills_evolution"]["embedding_model"],
    )

    t0 = time.time()
    library = pipeline.run(
        traj_dir=str(traj_dir),
        output_path=lib_path,
        num_epochs=args.num_epochs or cfg["skills_evolution"]["num_epochs"],
        max_traj_per_epoch=args.max_traj,
        checkpoint_dir=ck_dir,
    )
    elapsed = time.time() - t0

    logger.info(
        "[Stage 1] Done in %.1fs — %d skills saved to %s",
        elapsed, len(library), lib_path,
    )
    return library


def stage3_mi_evolution(cfg: dict, library, args: argparse.Namespace):
    """
    Stage 3 (MI-augmented): for each labeled error step, collect MI probe signals
    (logits entropy via vLLM API + mock attention/hidden-state), then run
    SkillEvolver with MI-enriched FailureCases.

    Saves evolved library to data/skills/library_mi.json.
    """
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    from mica.skills.failure_bridge import FailureCase, FailureCaseCollector, MISignal, SkillEvolver
    from mica.skills.embedding_service import make_embedding_service
    from mica.skills.llm_client import make_llm_client
    from mica.probes.logits_probe_api import LogitsProbeViaAPI
    from mica.probes.attention_probe import AttentionProbe
    from mica.probes.hidden_state_probe import HiddenStateProbe

    labeled_path = Path(cfg["data"]["labeled_dir"]) / "train_labeled.jsonl"
    traj_dir = Path(cfg["data"]["trajectories_dir"]) / "train"

    if not labeled_path.exists():
        logger.error("[Stage 3] labeled file not found: %s", labeled_path)
        sys.exit(1)

    labeled = [json.loads(l) for l in labeled_path.read_text().splitlines() if l.strip()]
    logger.info("[Stage 3] Loaded %d labeled entries", len(labeled))

    # Build traj_id_prefix → file mapping
    traj_map: dict[str, Path] = {}
    for p in traj_dir.glob("*.jsonl"):
        parts = p.stem.rsplit("_", 1)
        if len(parts) == 2:
            traj_map[parts[1]] = p

    # Initialize probes
    probe_cfg = cfg.get("probes", {})
    hook_dir = probe_cfg.get("hook_dir", "/tmp/mica_hooks")
    model_name = cfg["skills_evolution"]["llm_model"]
    base_url = cfg["skills_evolution"]["llm_base_url"]
    api_key = cfg["skills_evolution"].get("llm_api_key", "token-mica")

    logits_probe = LogitsProbeViaAPI(
        hook_dir=hook_dir,
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        timeout=30,
    )
    # Attention and hidden-state probes: use mock (requires local GPU, conflicts with server)
    attention_probe = AttentionProbe(hook_dir=hook_dir, model_name=model_name)
    hidden_probe = HiddenStateProbe(hook_dir=hook_dir, model_name=model_name)

    collector = FailureCaseCollector()
    mi_collected = 0
    missing = 0
    load_errors = 0

    limit = args.max_traj or len(labeled)
    for entry in labeled[:limit]:
        if entry.get("exhausted"):
            continue

        traj_id = entry["trajectory_id"]
        prefix = traj_id.split("-")[0]
        traj_path = traj_map.get(prefix)
        if traj_path is None:
            missing += 1
            continue

        try:
            meta, steps = TrajectoryRecorder.load(str(traj_path))
        except Exception as exc:
            logger.warning("Failed to load %s: %s", traj_path, exc)
            load_errors += 1
            continue

        error_step_id = entry.get("error_step_id")
        step_idx = (entry.get("error_step_index") or 0) - 1
        failed_action = None
        if 0 <= step_idx < len(steps):
            failed_action = steps[step_idx].action_content[:300]

        # Collect MI signals at error step
        mi_signal: MISignal | None = None
        if error_step_id:
            target_step = next((s for s in steps if s.step_id == error_step_id), None)

            # --- Logits entropy: real API call to running vLLM server ---
            try:
                logits_result = logits_probe.analyze(error_step_id, str(traj_path))
                logits_entropy = logits_result.metrics.get("logits_entropy", 2.0)
                is_mock = bool(logits_result.metrics.get("_mock", False))
            except Exception as exc:
                logger.debug("LogitsProbeViaAPI failed (%s): %s", traj_id, exc)
                logits_entropy, is_mock = 2.0, True

            # --- Attention probe: mock (requires local GPU, conflicts with server) ---
            if target_step is not None:
                attn_metrics = attention_probe._mock_metrics(target_step)
            else:
                attn_metrics = {"attention_to_goal": 0.5, "attention_to_last_tool": 0.5}

            # --- Hidden-state probe: mock (same reason) ---
            _hs_layers = [0, 8, 16, 24, 31]
            if target_step is not None:
                hidden_metrics = hidden_probe._mock_metrics(target_step, _hs_layers)
            else:
                hidden_metrics = {"anomaly_score": 0.0}

            mi_signal = MISignal(
                step_id=error_step_id,
                attention_to_goal=float(attn_metrics.get("attention_to_goal", 0.5)),
                logits_entropy=float(logits_entropy),
                hidden_anomaly_score=float(hidden_metrics.get("anomaly_score", 0.0)),
                probe_mock=is_mock,
            )
            mi_collected += 1

        case = FailureCase(
            trajectory_id=entry["trajectory_id"],
            task_id=entry.get("task_id", entry["trajectory_id"]),
            task_description=meta.task_description[:500],
            error_step_id=error_step_id,
            error_type=entry.get("error_type"),
            failed_action=failed_action,
            epoch=1,
            mi_signal=mi_signal,
        )
        collector.add(case)

    logger.info(
        "[Stage 3] Collected %d failure cases; MI signals: %d; "
        "missing traj: %d; load errors: %d",
        len(collector), mi_collected, missing, load_errors,
    )

    llm = make_llm_client(
        mock=args.mock,
        model=cfg["skills_evolution"]["llm_model"],
        base_url=cfg["skills_evolution"]["llm_base_url"],
        api_key=cfg["skills_evolution"].get("llm_api_key"),
    )
    embed = make_embedding_service(
        mock=args.mock,
        model_name=cfg["skills_evolution"]["embedding_model"],
    )

    # MI-augmented multi-round evolution: 每轮从 collector 中提案一次 skill 更新
    # 运行多轮以让 MI 信号充分指导不同失败类型的 skill 生成
    mi_epochs = args.mi_epochs if hasattr(args, "mi_epochs") and args.mi_epochs else 3
    evolver = SkillEvolver(llm, embed)

    t0 = time.time()
    import copy
    evolved = library
    for epoch in range(1, mi_epochs + 1):
        logger.info("[Stage 3] MI evolution epoch %d/%d ...", epoch, mi_epochs)
        prev_count = len(evolved)
        evolved = evolver.evolve(evolved, collector, reward=0.0)
        logger.info(
            "[Stage 3] Epoch %d done: %d → %d skills",
            epoch, prev_count, len(evolved),
        )
    elapsed = time.time() - t0

    mi_lib_path = str(Path(cfg["skills_evolution"]["library_path"]).parent / "library_mi.json")
    evolved.save(mi_lib_path)
    logger.info(
        "[Stage 3] MI-evolved library: %d → %d skills in %d epochs (%.1fs) → %s",
        len(library), len(evolved), mi_epochs, elapsed, mi_lib_path,
    )
    return evolved


def stage2_from_labeled(cfg: dict, library, args: argparse.Namespace):
    """
    Fast path: build FailureCases directly from data/labeled/train_labeled.jsonl
    (skips re-running LocationLoop, uses the 172 already-labeled entries).
    """
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    from mica.skills.failure_bridge import FailureCase, FailureCaseCollector, SkillEvolver
    from mica.skills.embedding_service import make_embedding_service
    from mica.skills.llm_client import make_llm_client

    labeled_path = Path(cfg["data"]["labeled_dir"]) / "train_labeled.jsonl"
    traj_dir = Path(cfg["data"]["trajectories_dir"]) / "train"

    if not labeled_path.exists():
        logger.error("[Stage 2] labeled file not found: %s", labeled_path)
        sys.exit(1)

    labeled = [json.loads(l) for l in labeled_path.read_text().splitlines() if l.strip()]
    logger.info("[Stage 2] Loaded %d labeled entries from %s", len(labeled), labeled_path)

    # Build traj_id_prefix → file mapping
    traj_map: dict[str, Path] = {}
    for p in traj_dir.glob("*.jsonl"):
        # file name format: task_id_<traj_id_prefix8>.jsonl
        parts = p.stem.rsplit("_", 1)
        if len(parts) == 2:
            traj_map[parts[1]] = p

    collector = FailureCaseCollector()
    missing = 0
    load_errors = 0

    limit = args.max_traj or len(labeled)
    for i, entry in enumerate(labeled[:limit]):
        if entry.get("exhausted"):
            continue
        traj_id = entry["trajectory_id"]
        prefix = traj_id.split("-")[0]  # first 8 hex chars

        traj_path = traj_map.get(prefix)
        if traj_path is None:
            logger.debug("No trajectory file for id prefix %s, skipping", prefix)
            missing += 1
            continue

        try:
            meta, steps = TrajectoryRecorder.load(str(traj_path))
        except Exception as exc:
            logger.warning("Failed to load %s: %s", traj_path, exc)
            load_errors += 1
            continue

        # Find failed_action from the labeled error_step_index
        failed_action = None
        step_idx = (entry.get("error_step_index") or 0) - 1  # 1-based → 0-based
        if 0 <= step_idx < len(steps):
            failed_action = steps[step_idx].action_content[:300]

        case = FailureCase(
            trajectory_id=entry["trajectory_id"],
            task_id=entry["task_id"],
            task_description=meta.task_description[:500],
            error_step_id=entry.get("error_step_id"),
            error_type=entry.get("error_type"),
            failed_action=failed_action,
            epoch=1,
        )
        collector.add(case)

    logger.info(
        "[Stage 2] Collected %d failure cases (missing traj: %d, load errors: %d)",
        len(collector), missing, load_errors,
    )

    llm = make_llm_client(mock=args.mock, model=cfg["skills_evolution"]["llm_model"],
                          base_url=cfg["skills_evolution"]["llm_base_url"],
                          api_key=cfg["skills_evolution"].get("llm_api_key"))
    embed = make_embedding_service(mock=args.mock,
                                   model_name=cfg["skills_evolution"]["embedding_model"])
    evolver = SkillEvolver(llm, embed)

    t0 = time.time()
    evolved = evolver.evolve(library, collector, reward=0.0)
    elapsed = time.time() - t0

    lib_path = cfg["skills_evolution"]["library_path"]
    evolved.save(lib_path)
    logger.info(
        "[Stage 2] Evolved library: %d → %d skills (%.1fs) saved to %s",
        len(library), len(evolved), elapsed, lib_path,
    )
    return evolved


def stage2_via_locator(cfg: dict, library, args: argparse.Namespace):
    """
    Full path: run FailureDrivenEvolutionPipeline (LocationLoop with skip_replay=True)
    on all failed trajectories. Makes one LLM call per trajectory.
    """
    from mica.error_locator.failure_evolution_bridge import FailureDrivenEvolutionPipeline
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    traj_dir = Path(cfg["data"]["trajectories_dir"]) / "train"
    log_dir = str(Path(cfg["logging"]["log_dir"]) / "phase3_evolution")

    # Collect failed trajectory paths
    failed_paths = []
    for p in sorted(traj_dir.glob("*.jsonl")):
        try:
            meta, _ = TrajectoryRecorder.load(str(p))
            if meta.success is False:
                failed_paths.append(str(p))
        except Exception:
            continue

    limit = args.max_traj or len(failed_paths)
    failed_paths = failed_paths[:limit]
    logger.info(
        "[Stage 2] Running LocationLoop on %d failed trajectories (skip_replay=True)",
        len(failed_paths),
    )

    locator_cfg = cfg["llm"]["error_locator"]
    replay_cfg = cfg["llm"]["act_agent"]

    pipeline = FailureDrivenEvolutionPipeline.create(
        locator_config=locator_cfg,
        replay_config=replay_cfg,
        mock=args.mock,
        loop_kwargs={
            "skip_replay": True,
            "log_dir": log_dir,
        },
    )

    t0 = time.time()
    evolved = pipeline.run(
        trajectory_paths=failed_paths,
        library=library,
        epoch=1,
        reward=0.0,
    )
    elapsed = time.time() - t0

    lib_path = cfg["skills_evolution"]["library_path"]
    evolved.save(lib_path)
    logger.info(
        "[Stage 2] Evolved library: %d → %d skills (%.1fs) saved to %s",
        len(library), len(evolved), elapsed, lib_path,
    )
    return evolved


# ── main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MICA end-to-end skills pipeline on SWE-Bench trajectories"
    )
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--stage", type=int, choices=[1, 2, 3], default=None,
                   help="Run only stage 1, 2, or 3 (default: both 1+2)")
    p.add_argument("--run-locator", action="store_true",
                   help="Stage 2: re-run LocationLoop instead of using labeled data")
    p.add_argument("--mi-evolution", action="store_true",
                   help="Also run Stage 3: MI-augmented evolution (saves library_mi.json)")
    p.add_argument("--mi-epochs", type=int, default=3,
                   help="Number of MI evolution rounds in Stage 3 (default: 3)")
    p.add_argument("--mock", action="store_true",
                   help="Use MockLLMClient / MockEmbeddingService (no vLLM needed)")
    p.add_argument("--force", action="store_true",
                   help="Rebuild library.json even if it already exists")
    p.add_argument("--max-traj", type=int, default=None,
                   help="Limit trajectories per stage (useful for debugging)")
    p.add_argument("--num-epochs", type=int, default=None,
                   help="Override skills_evolution.num_epochs from config")
    p.add_argument("--checkpoint-dir", default=None,
                   help="Save epoch checkpoints to this directory")
    p.add_argument("--traj-dir", default=None,
                   help="Override the trajectory directory for stage 1")
    p.add_argument("--library-path", default=None,
                   help="Override the output skill library path")
    p.add_argument("--llm-base-url", default=None,
                   help="Override the stage-1 LLM base URL")
    p.add_argument("--llm-api-key", default=None,
                   help="Override the stage-1 LLM API key")
    p.add_argument("--llm-model", default=None,
                   help="Override the stage-1 LLM model name")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Work from project root regardless of where script is invoked
    project_root = Path(__file__).parent.parent
    import os; os.chdir(project_root)

    cfg = load_config(args.config)

    # Ensure output dirs exist
    Path(cfg["skills_evolution"]["library_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["log_dir"]).mkdir(parents=True, exist_ok=True)

    run_stage1 = args.stage is None or args.stage == 1
    run_stage2 = (args.stage is None or args.stage == 2) and args.stage != 3
    run_stage3 = args.mi_evolution or args.stage == 3

    t_total = time.time()

    library = None
    if run_stage1:
        library = stage1_extract_skills(cfg, args)

    if run_stage2:
        if library is None:
            # Stage 2 only: load existing library
            from mica.skills.skill_model import SkillLibrary
            lib_path = cfg["skills_evolution"]["library_path"]
            if not Path(lib_path).exists():
                logger.error(
                    "library.json not found at %s — run Stage 1 first "
                    "(or pass --stage 1, then --stage 2)", lib_path
                )
                sys.exit(1)
            library = SkillLibrary.load(lib_path)
            logger.info("Loaded existing library: %d skills", len(library))

        if args.run_locator:
            library = stage2_via_locator(cfg, library, args)
        else:
            library = stage2_from_labeled(cfg, library, args)

    if run_stage3:
        if library is None:
            from mica.skills.skill_model import SkillLibrary
            lib_path = cfg["skills_evolution"]["library_path"]
            if not Path(lib_path).exists():
                logger.error(
                    "library.json not found at %s — run Stages 1+2 first.", lib_path
                )
                sys.exit(1)
            library = SkillLibrary.load(lib_path)
            logger.info("Loaded existing library for MI evolution: %d skills", len(library))
        library = stage3_mi_evolution(cfg, library, args)

    elapsed_total = time.time() - t_total
    logger.info("Pipeline complete in %.1fs. Final library: %d skills.", elapsed_total, len(library) if library else 0)

    mi_lib_path = str(Path(cfg["skills_evolution"]["library_path"]).parent / "library_mi.json")
    # Summary
    print("\n" + "=" * 60)
    print("MICA Pipeline Run Summary")
    print("=" * 60)
    if library is not None:
        print(f"  Final skill library : {len(library)} skills")
        print(f"  Saved to            : {args.library_path or cfg['skills_evolution']['library_path']}")
    if run_stage3:
        print(f"  MI-evolved library  : {mi_lib_path}")
    print(f"  Total time          : {elapsed_total:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
