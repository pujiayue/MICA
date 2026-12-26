"""Adapter: converts MIRCA JSONL trajectory files → SkillX-compatible dicts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

# SkillX trajectory schema used internally:
# {
#   "trajectory_id": str,
#   "task_id": str,
#   "user_task": str,            # problem description
#   "task_history": list[dict],  # list of {role, content, action_type}
#   "reward": float,             # 1.0 success / 0.0 failure / None unknown
#   "metadata": dict,            # final_patch, model, etc.
# }


def _load_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _records_to_trajectory(records: list[dict]) -> Optional[dict[str, Any]]:
    """Convert a list of JSONL records (one file) to a single trajectory dict."""
    meta = next((r for r in records if r.get("record_type") == "meta"), None)
    finish = next((r for r in records if r.get("record_type") == "finish"), None)

    if meta is None:
        return None

    # Merge observation_updates into steps (fill blank observations)
    obs_by_step: dict[str, str] = {}
    for r in records:
        if r.get("record_type") == "observation_update" and r.get("step_id") and r.get("observation"):
            obs_by_step[r["step_id"]] = r["observation"]

    task_history: list[dict] = []
    for r in records:
        if r.get("record_type") != "step":
            continue
        obs = r.get("observation") or obs_by_step.get(r.get("step_id", ""), "")
        task_history.append({
            "role": "assistant",
            "step_index": r.get("step_index"),
            "action_type": r.get("action_type", ""),
            "content": r.get("action_content", ""),
            "observation": obs,
            "raw_llm_output": r.get("raw_llm_output", ""),
        })

    success = finish.get("success") if finish else None
    reward = 1.0 if success is True else (0.0 if success is False else None)

    return {
        "trajectory_id": meta.get("trajectory_id", ""),
        "task_id": meta.get("task_id", ""),
        "user_task": meta.get("task_description", ""),
        "task_history": task_history,
        "reward": reward,
        "metadata": {
            "final_patch": meta.get("final_patch", ""),
            "model": meta.get("model", ""),
            "benchmark": meta.get("benchmark", "swe_bench"),
            "total_steps": finish.get("total_steps") if finish else len(task_history),
        },
    }


def load_trajectory_file(path: str | Path) -> Optional[dict[str, Any]]:
    """Load a single JSONL trajectory file → trajectory dict. Returns None on error."""
    path = Path(path)
    try:
        records = _load_records(path)
        traj = _records_to_trajectory(records)
        return traj
    except Exception as e:
        logger.warning("Failed to load trajectory %s: %s", path, e)
        return None


def iter_trajectories(
    traj_dir: str | Path,
    reward_filter: Optional[float] = None,
    max_count: Optional[int] = None,
) -> Iterator[dict[str, Any]]:
    """
    Yield trajectory dicts from a directory of JSONL files.

    Args:
        traj_dir: Directory containing *.jsonl trajectory files.
        reward_filter: If set, only yield trajectories with reward >= this value.
                       Use 0.5 to get only successes (reward=1.0).
        max_count: Maximum number of trajectories to yield.
    """
    traj_dir = Path(traj_dir)
    files = sorted(traj_dir.glob("*.jsonl"))
    yielded = 0
    for f in files:
        if max_count is not None and yielded >= max_count:
            break
        traj = load_trajectory_file(f)
        if traj is None:
            continue
        if reward_filter is not None and (traj["reward"] is None or traj["reward"] < reward_filter):
            continue
        yielded += 1
        yield traj


def load_all_trajectories(
    traj_dir: str | Path,
    reward_filter: Optional[float] = None,
    max_count: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Load all trajectories from directory into memory."""
    trajs = list(iter_trajectories(traj_dir, reward_filter=reward_filter, max_count=max_count))
    logger.info(
        "Loaded %d trajectories from %s (reward_filter=%s)",
        len(trajs),
        traj_dir,
        reward_filter,
    )
    return trajs


def summarize_trajectory(traj: dict[str, Any], max_steps: int = 20) -> str:
    """
    Build a compact text summary of a trajectory for LLM skill extraction.
    Strips raw_llm_output to keep token count manageable.
    """
    lines = [
        f"Task: {traj['task_id']}",
        f"Problem: {traj['user_task'][:600]}",
        "---",
        "Steps:",
    ]
    steps = traj.get("task_history", [])[:max_steps]
    for step in steps:
        action = step.get("action_type", "")
        content = str(step.get("content", ""))[:300]
        obs = str(step.get("observation", ""))[:200]
        lines.append(f"  [{step.get('step_index','')}] {action}: {content}")
        if obs.strip():
            lines.append(f"       → {obs}")
    if traj.get("metadata", {}).get("final_patch"):
        patch = traj["metadata"]["final_patch"][:400]
        lines += ["---", "Final patch (excerpt):", patch]
    return "\n".join(lines)
