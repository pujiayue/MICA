#!/usr/bin/env python3
"""Run durable AgentTracer-v2 and same-model Judge on frozen Lite trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import manage_yingboyun_lite_skills_training as common
from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mica.evaluation.feedback_baselines import (
    AgentTracerFeedbackProvider,
    LLMJudgeFeedbackProvider,
)


TEST_SHA256 = "3b24c2d079c9b6b9dec90637ec73d8499d7fa239a6c313a65342a62a81c61faa"
METHODS = ("agenttracer_v2", "llm_as_judge")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"non-object row in {path}")
            rows.append(value)
    return rows


def unique_index(rows: list[dict[str, Any]], key: str, expected: int) -> dict[str, dict[str, Any]]:
    indexed = {str(row.get(key) or ""): row for row in rows}
    if "" in indexed or len(rows) != expected or len(indexed) != expected:
        raise ValueError(f"expected {expected} unique {key} rows")
    return indexed


def endpoint_identity(base_url: str, api_key: str) -> set[str]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.load(response)
    return {str(item["id"]) for item in payload["data"]}


def build_trajectory(
    task: dict[str, Any],
    row: dict[str, Any],
    model_path: str,
    source: Path,
    source_row: Path,
) -> tuple[TrajectoryMeta, list[TrajectoryStep]]:
    task_id = str(task["instance_id"])
    history = list(row.get("history") or [])
    if not history:
        raise ValueError(f"empty OpenHands history: {task_id}")
    identity = json.dumps(
        {
            "task_id": task_id,
            "model": model_path,
            "source": str(source),
            "source_row_sha256": common.sha256_file(source_row),
        },
        sort_keys=True,
    ).encode()
    trajectory_id = hashlib.sha256(identity).hexdigest()[:32]
    timestamps = [str(event.get("timestamp") or "") for event in history]
    timestamps = [value for value in timestamps if value]
    meta = TrajectoryMeta(
        trajectory_id=trajectory_id,
        task_id=task_id,
        task_description=str(task.get("problem_statement") or row.get("instruction") or ""),
        benchmark="swebench_official_openhands",
        started_at=timestamps[0] if timestamps else "",
        finished_at=timestamps[-1] if timestamps else "",
        success=None,
        model=model_path,
    )
    by_tool = common.observations(history)
    steps: list[TrajectoryStep] = []
    for event in history:
        if event.get("kind") != "ActionEvent" or event.get("source") != "agent":
            continue
        step_index = len(steps) + 1
        action = event.get("action")
        tool_call = event.get("tool_call")
        action_payload = action if isinstance(action, dict) and action else tool_call
        if not action_payload:
            action_payload = {"summary": event.get("summary") or ""}
        action_type = "action"
        if isinstance(action, dict):
            action_type = str(action.get("kind") or event.get("tool_name") or action_type)
        else:
            action_type = str(event.get("tool_name") or action_type)
        tool_call_id = str(event.get("tool_call_id") or "")
        steps.append(
            TrajectoryStep(
                step_id=str(event.get("id") or f"{trajectory_id}-step-{step_index}"),
                step_index=step_index,
                timestamp=str(event.get("timestamp") or meta.started_at),
                action_type=action_type,
                action_content=json.dumps(action_payload, ensure_ascii=False),
                observation=by_tool.get(tool_call_id, ""),
                raw_llm_output=common.thought_text(event),
                metadata={
                    "source": "frozen_official_openhands_history",
                    "event_id": event.get("id"),
                    "tool_call_id": tool_call_id or None,
                },
            )
        )
    if not steps:
        raise ValueError(f"no agent ActionEvent in source history: {task_id}")
    meta.total_steps = len(steps)
    return meta, steps


def result_payload(attribution: Any) -> dict[str, Any]:
    raw_output = str(attribution.raw_output or "")
    if not raw_output:
        raise ValueError("diagnostic provider returned no model output")
    return {
        "provider": attribution.provider,
        "model": attribution.model,
        "error_step_id": attribution.error_step_id,
        "error_step_index": attribution.error_step_index,
        "reason": attribution.reason,
        "recommendation": attribution.recommendation,
        "confidence": attribution.confidence,
        "raw_output": raw_output,
    }


def write_status(output_root: Path, model_key: str, current: str = "") -> None:
    methods: dict[str, dict[str, int]] = {}
    for method in METHODS:
        case_root = output_root / model_key / method / "cases"
        complete = 0
        errors = 0
        for path in case_root.glob("*.json"):
            try:
                state = json.loads(path.read_text(encoding="utf-8")).get("status")
            except (OSError, json.JSONDecodeError):
                continue
            complete += state == "complete"
            errors += state == "error"
        pending = 150 - complete - errors
        methods[method] = {
            "complete": complete,
            "error": errors,
            "pending": pending,
            "terminal": complete + errors,
        }
    atomic_json(
        output_root / model_key / "status.json",
        {
            "schema_version": 1,
            "updated_at": utc_now(),
            "model_key": model_key,
            "current_task": current,
            "methods": methods,
            "complete": all(value["pending"] == 0 for value in methods.values()),
            "all_successful": all(
                value["complete"] == 150 for value in methods.values()
            ),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--official-model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="token-mica")
    parser.add_argument("--test-ids", required=True, type=Path)
    parser.add_argument("--dataset-json", required=True, type=Path)
    parser.add_argument("--predictions-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()

    test_ids = common.read_ids(args.test_ids, 150)
    if common.sha256_file(args.test_ids) != TEST_SHA256:
        raise ValueError("frozen Lite test150 SHA-256 mismatch")
    model_input = args.predictions_root / args.official_model
    predictions_path = model_input / "predictions.jsonl"
    provenance_path = model_input / "provenance.jsonl"
    predictions = unique_index(read_jsonl(predictions_path), "instance_id", 300)
    provenance = unique_index(read_jsonl(provenance_path), "instance_id", 300)
    tasks = unique_index(
        json.loads(args.dataset_json.read_text(encoding="utf-8")),
        "instance_id",
        300,
    )
    if endpoint_identity(args.base_url, args.api_key) != {args.model_path}:
        raise ValueError("same-model endpoint identity mismatch")

    protocol = {
        "schema_version": 1,
        "created_at": utc_now(),
        "dataset": "SWE-bench_Lite",
        "split": "frozen_test150",
        "split_sha256": TEST_SHA256,
        "model_key": args.model_key,
        "model_path": args.model_path,
        "official_prediction_model": args.official_model,
        "methods": list(METHODS),
        "temperature": 0.0,
        "max_output_tokens": 1024,
        "max_prompt_chars": 60000,
        "reasoning_effort": "low",
        "response_format": "json_object",
        "terminal_error_policy": "bounded_3_attempts",
        "same_model_endpoint": args.base_url,
        "source_predictions_sha256": common.sha256_file(predictions_path),
        "source_provenance_sha256": common.sha256_file(provenance_path),
        "reference_patch_supplied": False,
        "feedback": False,
        "rewind": False,
        "skills_or_memory": False,
        "test_time_evolution": False,
    }
    atomic_json(args.output_root / args.model_key / "protocol.json", protocol)
    config = {
        "model": args.model_path,
        "base_url": args.base_url,
        "api_key": args.api_key,
        "feedback_max_tokens": 1024,
        "feedback_reasoning_effort": "low",
        "feedback_context_max_chars": 60000,
        "max_prompt_chars": 60000,
    }
    providers = {
        "agenttracer_v2": AgentTracerFeedbackProvider(config),
        "llm_as_judge": LLMJudgeFeedbackProvider.from_act_config(config),
    }

    for task_id in test_ids:
        prediction = predictions[task_id]
        source = Path(str(provenance[task_id].get("source") or ""))
        try:
            if not source.is_dir():
                raise ValueError(f"missing frozen prediction source: {source}")
            row, source_row = common.source_row(
                source,
                task_id,
                str(prediction.get("model_patch") or ""),
            )
            meta, steps = build_trajectory(
                tasks[task_id], row, args.model_path, source, source_row
            )
        except Exception as exc:
            for method in METHODS:
                target = args.output_root / args.model_key / method / "cases" / f"{task_id}.json"
                atomic_json(
                    target,
                    {
                        "schema_version": 1,
                        "status": "error",
                        "error_kind": "frozen_input_error",
                        "task_id": task_id,
                        "error": f"{type(exc).__name__}: {exc}",
                        "updated_at": utc_now(),
                    },
                )
            write_status(args.output_root, args.model_key, task_id)
            continue

        for method in METHODS:
            target = args.output_root / args.model_key / method / "cases" / f"{task_id}.json"
            if target.is_file():
                try:
                    if json.loads(target.read_text(encoding="utf-8")).get("status") == "complete":
                        continue
                except (OSError, json.JSONDecodeError):
                    pass
            last_error = ""
            for attempt in range(1, args.max_attempts + 1):
                try:
                    attribution = providers[method].analyze(meta, steps)
                    atomic_json(
                        target,
                        {
                            "schema_version": 1,
                            "status": "complete",
                            "completed_at": utc_now(),
                            "task_id": task_id,
                            "trajectory_id": meta.trajectory_id,
                            "trajectory_steps": len(steps),
                            "method": method,
                            "model": args.model_path,
                            "temperature": 0.0,
                            "source": str(source),
                            "source_row": str(source_row),
                            "source_row_sha256": common.sha256_file(source_row),
                            "prediction_sha256": hashlib.sha256(
                                json.dumps(prediction, sort_keys=True).encode()
                            ).hexdigest(),
                            "diagnosis": result_payload(attribution),
                            "method_boundaries": {
                                "feedback_applied": False,
                                "rewind": False,
                                "reference_patch_supplied": False,
                            },
                        },
                    )
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < args.max_attempts:
                        time.sleep(2 * attempt)
            else:
                atomic_json(
                    target,
                    {
                        "schema_version": 1,
                        "status": "error",
                        "error_kind": "diagnostic_call_error",
                        "task_id": task_id,
                        "method": method,
                        "attempts": args.max_attempts,
                        "error": last_error,
                        "updated_at": utc_now(),
                    },
                )
            write_status(args.output_root, args.model_key, task_id)
    write_status(args.output_root, args.model_key)
    status = json.loads(
        (args.output_root / args.model_key / "status.json").read_text(encoding="utf-8")
    )
    return 0 if status["complete"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
