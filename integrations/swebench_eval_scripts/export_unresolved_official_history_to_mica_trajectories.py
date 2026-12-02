#!/usr/bin/env python3
"""Export official OpenHands unresolved histories to MICA trajectory JSONL.

CA Rewind consumes MICA ``TrajectoryRecorder`` JSONL files. The official
OpenHands benchmark rows already contain the full SDK event history, so this
script converts only officially evaluated ``unresolved`` cases into the
trajectory format used by ``scripts/run_ca_rewind_loop.py``.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_incremental_eval"
TASKS = ROOT / "mica_project/data/swebench_lite_tasks.json"
DEFAULT_OUT = ROOT / "mica_project/data/trajectories/official_qwen36_baseline_unresolved_20260718"
DEFAULT_TASK_FILE = ROOT / "mica_project/data/evaluation/qwen36_baseline_unresolved_for_ca_rewind_20260718.json"


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def read_ids_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"IDs file must contain a JSON list or one ID per line: {path}")
    return value


def read_jsonl_first(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    for line in text.splitlines():
        if line.strip():
            return json.loads(line)
    raise ValueError(f"empty jsonl: {path}")


def text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(value, dict):
        txt = value.get("text")
        if isinstance(txt, str):
            return txt
    return ""


def action_content(event: dict[str, Any]) -> str:
    action = event.get("action") if isinstance(event.get("action"), dict) else {}
    kind = action.get("kind") or ""
    tool_name = event.get("tool_name") or ""
    if tool_name == "terminal" or kind == "TerminalAction":
        return action.get("command") or event.get("summary") or ""
    if tool_name == "file_editor" or kind == "FileEditorAction":
        payload = {k: v for k, v in action.items() if k != "kind" and v is not None}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return event.get("summary") or json.dumps(action, ensure_ascii=False, sort_keys=True)


def observation_text(event: dict[str, Any]) -> str:
    observation = event.get("observation")
    if isinstance(observation, dict):
        parts: list[str] = []
        for item in observation.get("content") or []:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            text = "\n".join(parts)
        else:
            text = json.dumps(observation, ensure_ascii=False, sort_keys=True)
        exit_code = observation.get("exit_code")
        if exit_code is not None:
            text += f"\n[exit_code={exit_code}]"
        return text
    return str(observation or "")


def expected_workspace_repo(metadata: dict[str, Any]) -> str:
    repo = str(metadata.get("repo") or "").strip().rstrip("/")
    return repo.rsplit("/", 1)[-1] if repo else ""


def history_workspace_repos(row: dict[str, Any]) -> set[str]:
    """Return explicit ``/workspace/<repo>`` references in a SDK history."""
    chunks: list[str] = []
    for event in row.get("history") or []:
        msg = event.get("llm_message")
        if isinstance(msg, dict):
            chunks.append(text_content(msg.get("content")))
        action = event.get("action")
        if isinstance(action, dict):
            chunks.extend(str(value) for value in action.values() if isinstance(value, str))
    return set(re.findall(r"/workspace/([^/\s'\"]+)", "\n".join(chunks)))


def validate_source_row(
    instance_id: str, row: dict[str, Any], metadata: dict[str, Any], source: Path
) -> None:
    """Reject cross-case/cross-repository OpenHands history contamination."""
    row_id = str(row.get("instance_id") or "")
    nested = row.get("instance") if isinstance(row.get("instance"), dict) else {}
    nested_id = str(nested.get("instance_id") or "")
    if row_id != instance_id or (nested_id and nested_id != instance_id):
        raise ValueError(
            f"source row ID mismatch for {instance_id}: row={row_id!r}, "
            f"nested={nested_id!r}, source={source}"
        )

    expected_repo = expected_workspace_repo(metadata)
    referenced_repos = history_workspace_repos(row)
    if expected_repo and referenced_repos and expected_repo not in referenced_repos:
        raise ValueError(
            f"history repository mismatch for {instance_id}: expected "
            f"/workspace/{expected_repo}/, observed={sorted(referenced_repos)}, "
            f"source={source}"
        )


def task_description(row: dict[str, Any], metadata: dict[str, Any]) -> str:
    # Dataset metadata is authoritative.  A benchmark row can have a valid
    # instance_id while its remote conversation history belongs to another
    # case, so never let an unverified history replace the frozen statement.
    authoritative = metadata.get("problem_statement") or metadata.get("issue_description")
    if authoritative:
        return str(authoritative)
    for event in row.get("history") or []:
        msg = event.get("llm_message")
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = text_content(msg.get("content"))
            if content.strip():
                return content
    return ""


def convert_one(instance_id: str, out_dir: Path, metadata: dict[str, Any]) -> Path:
    case_dir = EVAL_ROOT / safe_id(instance_id)
    status = read_json(case_dir / "status.json")
    maxiter_prediction = case_dir / "prediction.maxiter500.jsonl"
    prediction_name = (
        maxiter_prediction.name
        if maxiter_prediction.exists()
        or status.get("resolution_policy") == "max_iterations_500_terminal"
        else "prediction.jsonl"
    )
    prediction_path = case_dir / prediction_name
    row = read_jsonl_first(prediction_path)
    validate_source_row(instance_id, row, metadata, prediction_path)
    history = row.get("history") or []
    trajectory_id = str(uuid4())
    output = out_dir / f"{instance_id}_{trajectory_id[:8]}.jsonl"

    pending: dict[str, dict[str, Any]] = {}
    steps: list[dict[str, Any]] = []
    started_at = ""
    finished_at = ""

    for event in history:
        if not started_at and isinstance(event.get("timestamp"), str):
            started_at = event["timestamp"]
        if isinstance(event.get("timestamp"), str):
            finished_at = event["timestamp"]
        if event.get("kind") == "ActionEvent":
            tool_name = event.get("tool_name") or "unknown"
            if tool_name not in {"terminal", "file_editor"}:
                continue
            step = {
                "record_type": "step",
                "step_id": event.get("id") or str(uuid4()),
                "step_index": len(steps) + 1,
                "timestamp": event.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                "action_type": tool_name,
                "action_content": action_content(event),
                "observation": "",
                "raw_llm_output": text_content(event.get("thought")) or event.get("reasoning_content") or "",
                "pre_action_state_path": None,
                "metadata": {
                    "official_event_id": event.get("id"),
                    "tool_call_id": event.get("tool_call_id"),
                    "source": "official_openhands_history",
                },
            }
            steps.append(step)
            pending[str(event.get("id"))] = step
        elif event.get("kind") == "ObservationEvent":
            action_id = str(event.get("action_id"))
            step = pending.get(action_id)
            if step is not None:
                step["observation"] = observation_text(event)

    meta = {
        "record_type": "meta",
        "trajectory_id": trajectory_id,
        "task_id": instance_id,
        "task_description": task_description(row, metadata),
        "benchmark": "swebench_official_openhands",
        "started_at": started_at or datetime.now(timezone.utc).isoformat(),
        "finished_at": "",
        "success": None,
        "total_steps": 0,
        "model": "openai/Qwen3.6-35B-A3B",
        "final_patch": "",
    }
    patch = row.get("test_result", {}).get("git_patch") or row.get("model_patch") or ""
    finish = {
        "record_type": "finish",
        "success": False,
        "total_steps": len(steps),
        "finished_at": finished_at or datetime.now(timezone.utc).isoformat(),
        "final_patch": patch,
        "error": "official_swebench_eval_unresolved",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    # A refresh replaces the trajectory for this task instead of accumulating
    # multiple randomly named copies that can later be selected arbitrarily.
    for stale in out_dir.glob(f"{instance_id}_*.jsonl"):
        stale.unlink()
    records = [meta, *steps, finish]
    output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    return output


def unresolved_ids() -> list[str]:
    ids: list[str] = []
    for status_path in sorted(EVAL_ROOT.glob("*/status.json")):
        status = read_json(status_path)
        if status.get("status") == "unresolved" and isinstance(status.get("instance_id"), str):
            ids.append(status["instance_id"])
    return ids


def main() -> None:
    global EVAL_ROOT, TASKS
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK_FILE)
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Optional JSON list of instance IDs to export instead of all currently unresolved IDs.",
    )
    args = parser.parse_args()
    EVAL_ROOT = args.eval_root.resolve()
    TASKS = args.tasks.resolve()

    tasks = {row["instance_id"]: row for row in read_json(TASKS)}
    ids = read_ids_file(args.ids_file) if args.ids_file else unresolved_ids()
    if not ids:
        raise SystemExit("no unresolved cases found")

    written = []
    for instance_id in ids:
        written.append(convert_one(instance_id, args.out_dir, tasks.get(instance_id, {})))

    args.task_file.parent.mkdir(parents=True, exist_ok=True)
    args.task_file.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")

    print(f"unresolved={len(ids)}")
    print(f"task_file={args.task_file}")
    print(f"traj_dir={args.out_dir}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
