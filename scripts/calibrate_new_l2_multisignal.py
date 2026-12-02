#!/usr/bin/env python3
"""Collect and freeze train-only multi-signal thresholds for new MICA L2.

The collector samples the ground-truth-assisted frozen *training* trajectories.
It never reads the held-out test selection.  Every model-derived value is
obtained from the live logits/attention endpoints and is resumably persisted
before thresholds are fitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from mica.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mica.probes.attention_probe import AttentionProbe
from mica.probes.logits_probe import LogitsEntropyProbe


PHASES = ("explore", "edit", "test")
_TEST_RE = re.compile(r"(?:pytest|tox|unittest|test(?:s|ing)?\b|check\b|verify)", re.I)
_EDIT_RE = re.compile(
    r"(?:apply_patch|str_replace|create_file|write_file|sed\s+-i|cat\s*>|"
    r"file_editor|patch\b)", re.I,
)
_ERROR_RE = re.compile(
    r"(?:\bFAILED\b|AssertionError|Traceback \(most recent call last\)|"
    r"\b[A-Za-z]+Error:|\b[A-Za-z]+Exception:|command not found|"
    r"no such file or directory|patch does not apply)", re.I,
)


def stable_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_latest_jsonl(path: Path, key: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = str(row.get(key) or "")
        if value:
            rows[value] = row
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def index_training_trajectories(
    directory: Path, task_ids: Iterable[str],
) -> dict[str, Path]:
    """Resolve frozen training trajectories with recorder ID suffixes.

    Training exports are named ``<task_id>_<trajectory_id>.jsonl`` while some
    earlier collectors used ``<task_id>.jsonl``.  Match only a known labelled
    task ID and fail closed on ambiguity; never infer cases from another split.
    """
    indexed: dict[str, Path] = {}
    for task_id in sorted(set(task_ids)):
        exact = directory / f"{task_id}.jsonl"
        candidates = [exact] if exact.is_file() else sorted(
            path for path in directory.glob(f"{task_id}_*.jsonl")
            if path.is_file()
        )
        if len(candidates) > 1:
            raise RuntimeError(
                f"ambiguous frozen training trajectories for {task_id}: "
                f"{[path.name for path in candidates]}"
            )
        if candidates:
            indexed[task_id] = candidates[0]
    return indexed


def execution_phase(step: TrajectoryStep) -> str:
    text = f"{step.action_type}\n{step.action_content}\n{step.raw_llm_output}"
    if _TEST_RE.search(text):
        return "test"
    if _EDIT_RE.search(text) or "edit" in (step.action_type or "").lower():
        return "edit"
    return "explore"


def exit_code(observation: str) -> int | None:
    match = re.search(r"\[exit_code=(-?\d+)\]", observation or "")
    return int(match.group(1)) if match else None


def environment_error(step: TrajectoryStep) -> bool:
    code = exit_code(step.observation)
    return bool(_ERROR_RE.search(step.observation or "")) or (
        code is not None and code != 0
    )


def test_failure(step: TrajectoryStep) -> bool:
    return execution_phase(step) == "test" and environment_error(step)


def tool_observation_consistency(step: TrajectoryStep) -> float:
    """A deterministic environment signal, not a locator or a learned judge.

    Successful tool execution is fully consistent.  Explicit tool failures are
    inconsistent; a failure during an intentionally diagnostic test receives a
    middle score because the observation is still informative and expected.
    """
    code = exit_code(step.observation)
    if code == 0:
        return 1.0
    if environment_error(step):
        return 0.5 if execution_phase(step) == "test" else 0.0
    return 0.75 if (step.observation or "").strip() else 0.25


def repeated_action(steps: list[TrajectoryStep], index: int) -> bool:
    if index <= 0:
        return False
    current = re.sub(r"\s+", " ", steps[index].action_content or "").strip().lower()
    previous = re.sub(r"\s+", " ", steps[index - 1].action_content or "").strip().lower()
    return bool(current and current == previous)


def selected_indices(steps: list[TrajectoryStep], error_step: int) -> list[int]:
    by_number = {step.step_index: index for index, step in enumerate(steps)}
    if error_step not in by_number:
        return []
    positive = by_number[error_step]
    phase = execution_phase(steps[positive])
    same_phase = [
        index for index, step in enumerate(steps)
        if index != positive and execution_phase(step) == phase
    ]
    negatives: list[int] = []
    if same_phase:
        negatives.append(min(same_phase, key=lambda index: abs(index - positive)))
    other = [index for index in range(len(steps)) if index != positive and index not in negatives]
    if other:
        # Deterministic broad negative: farthest step supplies non-local normal context.
        negatives.append(max(other, key=lambda index: abs(index - positive)))
    return list(dict.fromkeys([positive, *negatives]))


def real_metrics(result: Any, required: Iterable[str]) -> dict[str, Any]:
    if not getattr(result, "success", False):
        raise RuntimeError(getattr(result, "error", "probe failed"))
    metrics = dict(result.metrics)
    if metrics.get("_mock") or metrics.get("_approx"):
        raise RuntimeError(f"non-real probe result: {metrics.get('_source')}")
    missing = [name for name in required if metrics.get(name) is None]
    if missing:
        raise RuntimeError(f"probe omitted required metrics: {missing}")
    return metrics


def classify_rows(values: list[dict[str, Any]], metric: str, direction: str) -> tuple[float, dict[str, float]]:
    labelled = [(float(row[metric]), bool(row["is_error_step"])) for row in values if row.get(metric) is not None]
    positives = [value for value, label in labelled if label]
    negatives = [value for value, label in labelled if not label]
    if not positives or not negatives:
        raise RuntimeError(f"metric {metric} lacks both calibration classes")
    unique = sorted({value for value, _ in labelled})
    candidates = unique if len(unique) == 1 else [
        (left + right) / 2.0 for left, right in zip(unique, unique[1:])
    ]
    candidates.extend((min(unique), max(unique)))
    scored = []
    for threshold in candidates:
        predicate = (
            (lambda value: value >= threshold)
            if direction == "high"
            else (lambda value: value <= threshold)
        )
        tp = sum(predicate(value) for value in positives)
        fp = sum(predicate(value) for value in negatives)
        fn = len(positives) - tp
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        fpr = fp / len(negatives)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        scored.append((fpr <= 0.25, f1, recall, -fpr, threshold, precision, fpr))
    admissible = [row for row in scored if row[0]]
    chosen = max(admissible or scored, key=lambda row: row[1:4])
    _, f1, recall, neg_fpr, threshold, precision, fpr = chosen
    return float(threshold), {
        "precision": round(precision, 6), "recall": round(recall, 6),
        "fpr": round(fpr, 6), "f1": round(f1, 6),
        "positive_count": len(positives), "negative_count": len(negatives),
    }


def fit_thresholds(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    specs = {
        "entropy_threshold": ("entropy_norm", "high"),
        "entropy_delta_threshold": ("entropy_delta", "high"),
        "top1_probability_threshold": ("top1_probability", "low"),
        "top1_top2_margin_threshold": ("top1_top2_margin", "low"),
        "goal_alignment_threshold": ("goal_alignment", "low"),
        "goal_alignment_delta_threshold": ("goal_alignment_delta", "low"),
        "tool_observation_consistency_threshold": ("tool_observation_consistency", "low"),
    }
    thresholds: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, Any] = {}
    global_thresholds: dict[str, float] = {}
    global_diagnostics: dict[str, Any] = {}
    for output_name, (metric, direction) in specs.items():
        value, diag = classify_rows(rows, metric, direction)
        global_thresholds[output_name] = value
        global_diagnostics[output_name] = diag
    for phase in PHASES:
        phase_rows = [row for row in rows if row["execution_phase"] == phase]
        phase_values: dict[str, float] = {}
        phase_diag: dict[str, Any] = {}
        for output_name, (metric, direction) in specs.items():
            try:
                value, diag = classify_rows(phase_rows, metric, direction)
                diag["inherited_global"] = False
            except RuntimeError:
                value = global_thresholds[output_name]
                diag = {**global_diagnostics[output_name], "inherited_global": True}
            phase_values[output_name] = value
            phase_diag[output_name] = diag
        thresholds[phase] = phase_values
        diagnostics[phase] = phase_diag
    return thresholds, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--labels-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--act-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--attention-url", default="http://127.0.0.1:8011")
    parser.add_argument("--api-key", default="token-mica")
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    observations_path = args.output_dir / "observations.jsonl"
    manifest_path = args.output_dir / "frozen_multisignal_gate.json"
    labels = load_latest_jsonl(args.labels_results, "task_id")
    trajectory_paths = index_training_trajectories(args.trajectories, labels)
    eligible = sorted(
        task_id for task_id, row in labels.items()
        if row.get("ground_truth_assisted") is True
        and row.get("error_step_index") is not None
        and task_id in trajectory_paths
    )
    if args.max_cases:
        eligible = eligible[: args.max_cases]
    if not eligible:
        raise SystemExit("no ground-truth-assisted train trajectories")

    common = {
        "base_url": args.act_url, "api_key": args.api_key,
        "served_model_name": args.served_model,
    }
    logits = LogitsEntropyProbe(str(args.output_dir / "hooks"), args.served_model, common)
    attention = AttentionProbe(
        str(args.output_dir / "hooks"), args.served_model,
        {**common, "attn_hook_server_url": args.attention_url,
         "require_direct_internal_hooks": True},
    )
    cached = load_latest_jsonl(observations_path, "sample_key")
    probe_cache: dict[tuple[str, int], dict[str, Any]] = {}
    # The two probes live on separate GPUs on Yingboyun.  Issue them together
    # so calibration does not alternate GPU0/GPU1 idle periods.
    probe_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="l2-calibration")

    def probe(task_id: str, path: Path, steps: list[TrajectoryStep], index: int) -> dict[str, Any]:
        key = (task_id, steps[index].step_index)
        if key in probe_cache:
            return probe_cache[key]
        sample_key = f"{task_id}:{steps[index].step_index}"
        prior = cached.get(sample_key)
        if prior and prior.get("probe_complete") is True:
            metrics = dict(prior["probe_metrics"])
            probe_cache[key] = metrics
            return metrics
        step = steps[index]
        logits_future = probe_pool.submit(logits.analyze, step.step_id, str(path))
        attention_future = probe_pool.submit(attention.analyze, step.step_id, str(path))
        lm = real_metrics(
            logits_future.result(),
            ("logits_entropy", "entropy_k", "top1_prob", "top1_top2_margin"),
        )
        am = real_metrics(
            attention_future.result(),
            ("attention_to_goal", "attention_to_last_tool"),
        )
        metrics = {**lm, **am}
        probe_cache[key] = metrics
        return metrics

    emitted = set(cached)
    started = time.time()
    for case_number, task_id in enumerate(eligible, 1):
        path = trajectory_paths[task_id]
        _, steps = TrajectoryRecorder.load(path)
        error_step = int(labels[task_id]["error_step_index"])
        for index in selected_indices(steps, error_step):
            sample_key = f"{task_id}:{steps[index].step_index}"
            if sample_key in emitted:
                continue
            current = probe(task_id, path, steps, index)
            previous = probe(task_id, path, steps, index - 1) if index > 0 else current
            row = {
                "schema_version": 1,
                "sample_key": sample_key,
                "task_id": task_id,
                "trajectory_sha256": stable_sha256(path),
                "step_id": steps[index].step_id,
                "step_index": steps[index].step_index,
                "is_error_step": steps[index].step_index == error_step,
                "execution_phase": execution_phase(steps[index]),
                "entropy_norm": float(current["entropy_norm"]),
                "entropy_delta": float(current["entropy_norm"] - previous["entropy_norm"]),
                "top1_probability": float(current["top1_prob"]),
                "top1_top2_margin": float(current["top1_top2_margin"]),
                "goal_alignment": float(current["attention_to_goal"]),
                "goal_alignment_delta": float(
                    current["attention_to_goal"] - previous["attention_to_goal"]
                ),
                "tool_observation_consistency": tool_observation_consistency(steps[index]),
                "environment_error": environment_error(steps[index]),
                "repeated_action": repeated_action(steps, index),
                "test_failure": test_failure(steps[index]),
                "probe_complete": True,
                "probe_metrics": current,
                "previous_probe_metrics": previous,
                "split_role": "train_dev",
            }
            append_jsonl(observations_path, row)
            cached[sample_key] = row
            emitted.add(sample_key)
        print(
            f"[{case_number}/{len(eligible)}] {task_id} samples={len(emitted)} "
            f"elapsed={time.time()-started:.1f}s", flush=True,
        )

    rows = [row for row in cached.values() if row.get("probe_complete") is True]
    thresholds, diagnostics = fit_thresholds(rows)
    manifest = {
        "schema_version": 2,
        "calibration_key": {
            "model": args.model, "dataset": args.dataset,
            "execution_phase": "phase_aware",
        },
        "phase_thresholds": thresholds,
        "fit_diagnostics": diagnostics,
        "sequence_window": 3, "sequence_required": 2,
        "independent_signal_required": 2, "cooldown_steps": 4,
        "max_strong_interventions": 2, "locator_window_steps": 8,
        "enable_multi_signal_gate": True,
        "enable_sequence_trigger": True, "enable_locator": True,
        "enable_transactional_restore": True,
        "enable_dynamic_mi_skills": True,
        "frozen": True, "calibration_split": "train_dev",
        "split_role": "train_dev", "heldout_test_observation_count": 0,
        "train_case_count": len(eligible), "observation_count": len(rows),
        "positive_count": sum(bool(row["is_error_step"]) for row in rows),
        "negative_count": sum(not bool(row["is_error_step"]) for row in rows),
        "source_labels_sha256": stable_sha256(args.labels_results),
        "observations_sha256": stable_sha256(observations_path),
        "served_model": args.served_model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    temporary = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, manifest_path)
    os.chmod(manifest_path, 0o444)
    probe_pool.shutdown(wait=True)
    print(f"frozen calibration: {manifest_path} observations={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
