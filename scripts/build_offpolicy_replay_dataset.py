"""Build an off-policy teacher dataset from successful CA-Rewind replays.

Each output row is one successful replay step:
  input: task + current step state summary
  target: teacher next action
  metadata: CA feedback, error type, source run, patch success evidence

This is the MICA analogue of off-policy teacher trajectory distillation: use
successful CA-assisted replay trajectories as high-quality teacher behavior.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(errors="ignore").splitlines() if line.strip()]


def load_successful_rounds(result_paths: list[Path]) -> list[dict[str, Any]]:
    rounds = []
    for result_path in result_paths:
        for row in read_jsonl(result_path):
            if not row.get("final_success"):
                continue
            for round_ in row.get("rounds", []):
                if round_.get("rewind_success") and round_.get("new_trajectory_path"):
                    rounds.append({
                        "result_path": str(result_path),
                        "task_id": row.get("task_id"),
                        "trajectory_id": row.get("trajectory_id"),
                        "error_type": row.get("predicted_error_type") or row.get("error_type"),
                        "error_step_id": row.get("error_step_id"),
                        "error_step_index": row.get("error_step_index"),
                        "locate_reason": row.get("locate_reason", ""),
                        "ca_feedback": round_.get("ca_feedback", ""),
                        "round_num": round_.get("round_num"),
                        "replay_path": round_.get("new_trajectory_path"),
                    })
                    break
    return rounds


def _round_num_from_path(path: Path) -> int | None:
    for part in reversed(path.parts):
        if part.startswith("round") and part[5:].isdigit():
            return int(part[5:])
    return None


def load_replay_steps(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    meta = {}
    steps = []
    finish = None
    for rec in read_jsonl(path):
        kind = rec.get("record_type")
        if kind == "meta":
            meta = rec
        elif kind == "step":
            steps.append(rec)
        elif kind == "observation_update":
            if steps and rec.get("step_id") == steps[-1].get("step_id"):
                steps[-1]["observation"] = rec.get("observation", "")
        elif kind == "finish":
            finish = rec
    return meta, steps, finish


def load_successful_replays(replay_roots: list[Path]) -> list[dict[str, Any]]:
    """Scan E63-style replay roots where task results omit per-round metadata."""
    rounds = []
    seen: set[Path] = set()
    for root in replay_roots:
        for replay_path in sorted(root.rglob("replay_*.jsonl")):
            replay_path = replay_path.resolve()
            if replay_path in seen:
                continue
            seen.add(replay_path)
            meta, _, finish = load_replay_steps(replay_path)
            if not finish or not finish.get("success"):
                continue
            task_id = meta.get("task_id")
            rounds.append({
                "result_path": "",
                "task_id": task_id,
                "trajectory_id": meta.get("trajectory_id"),
                "error_type": "",
                "error_step_id": None,
                "error_step_index": None,
                "locate_reason": "",
                "ca_feedback": "",
                "round_num": _round_num_from_path(replay_path),
                "replay_path": str(replay_path),
                "teacher": f"ca_rewind_success_replay:{root.name}",
            })
    return rounds


def build_rows(round_meta: dict[str, Any], max_steps_per_traj: int | None = None) -> list[dict[str, Any]]:
    replay_path = Path(round_meta["replay_path"])
    if not replay_path.exists():
        return []
    meta, steps, finish = load_replay_steps(replay_path)
    if not finish or not finish.get("success"):
        return []

    rows = []
    history: list[str] = []
    selected_steps = steps[:max_steps_per_traj] if max_steps_per_traj else steps
    for step in selected_steps:
        action_type = step.get("action_type", "")
        action_content = step.get("action_content", "")
        if action_type == "finish":
            continue
        state_summary = "\n".join(history[-6:]) if history else "(start of successful replay)"
        rows.append({
            "task_id": round_meta.get("task_id"),
            "source_result_path": round_meta.get("result_path", ""),
            "source_replay_path": str(replay_path),
            "teacher": round_meta.get("teacher", "ca_rewind_success_replay"),
            "error_type": round_meta.get("error_type"),
            "error_step_id": round_meta.get("error_step_id"),
            "error_step_index": round_meta.get("error_step_index"),
            "round_num": round_meta.get("round_num"),
            "input": {
                "task_description": meta.get("task_description", ""),
                "state_summary": state_summary,
                "ca_feedback": round_meta.get("ca_feedback", ""),
                "locate_reason": round_meta.get("locate_reason", ""),
            },
            "target": {
                "action_type": action_type,
                "action_content": action_content,
            },
            "observation_after_action": step.get("observation", "")[:2000],
            "final_patch": (finish.get("final_patch") or "")[:4000],
        })
        obs = (step.get("observation") or "").replace("\n", " ")[:180]
        history.append(f"{step.get('step_index')}. [{action_type}] {action_content[:180]} -> {obs}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=[], help="CA-Rewind results.jsonl files")
    ap.add_argument("--replay-roots", nargs="*", default=[], help="Directories containing replay_*.jsonl trajectories")
    ap.add_argument("--output", required=True, help="Output dataset JSONL")
    ap.add_argument("--max-steps-per-traj", type=int, default=None)
    args = ap.parse_args()

    if not args.results and not args.replay_roots:
        ap.error("provide at least one --results file or --replay-roots directory")

    rounds = []
    if args.results:
        rounds.extend(load_successful_rounds([Path(p) for p in args.results]))
    if args.replay_roots:
        rounds.extend(load_successful_replays([Path(p) for p in args.replay_roots]))
    rows = []
    missing = 0
    for r in rounds:
        built = build_rows(r, max_steps_per_traj=args.max_steps_per_traj)
        if not built:
            missing += 1
        rows.extend(built)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""))
    summary = {
        "input_result_files": args.results,
        "input_replay_roots": args.replay_roots,
        "successful_replay_rounds": len(rounds),
        "missing_or_unreadable_replays": missing,
        "dataset_rows": len(rows),
        "output": str(out),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
