#!/usr/bin/env python3
"""Collect and freeze same-model direct MI probes for fixed locator steps.

This is intended for checkpoints that require both GPUs for one replica.  It
runs attention and hidden-state HookLLM passes sequentially, then freezes the
observations for exact trajectory hashes and locator-selected step IDs.  The
Act/CA phase can subsequently use both GPUs without loading extra model copies.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import stat
import statistics
import sys
import time
import urllib.request

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from mica.act_agent.trajectory_recorder import TrajectoryRecorder  # noqa: E402
from mica.probes.attention_probe import AttentionProbe  # noqa: E402
from mica.probes.frozen_probe_cache import (  # noqa: E402
    file_sha256,
    validate_frozen_probe_cache,
)
from mica.probes.hidden_state_probe import HiddenStateProbe  # noqa: E402

PROBES = {
    "attention": (AttentionProbe, "get_attention_to_goal", "direct_attention_hook"),
    "hidden_states": (
        HiddenStateProbe,
        "get_hidden_state_norm",
        "direct_hidden_state_hook",
    ),
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def trajectory_index(root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted((root / "trajectories").glob("*.jsonl")):
        meta, _ = TrajectoryRecorder.load(str(path))
        trajectory_id = str(meta.trajectory_id)
        if not trajectory_id or trajectory_id in result:
            raise RuntimeError(f"duplicate/empty trajectory_id in {path}")
        result[trajectory_id] = path.resolve()
    return result


def expected_targets(root: Path) -> dict[tuple[str, str], dict]:
    trajectories = trajectory_index(root)
    targets: dict[tuple[str, str], dict] = {}
    for backend, relative in (
        ("agentracer", "diagnoses/agenttracer/results.jsonl"),
        ("llmjudge", "diagnoses/llm_judge/results.jsonl"),
    ):
        for row in read_jsonl(root / relative):
            trajectory_id = str(row.get("trajectory_id") or "")
            step_id = str(row.get("error_step_id") or "")
            trajectory = trajectories.get(trajectory_id)
            if not step_id or trajectory is None:
                raise RuntimeError(
                    f"{backend} diagnosis lacks a matching trajectory/step: "
                    f"task={row.get('task_id')} trajectory_id={trajectory_id!r}"
                )
            sha = file_sha256(trajectory)
            key = (step_id, sha)
            target = targets.setdefault(key, {
                "task_ids": set(),
                "backends": set(),
                "trajectory_id": trajectory_id,
                "trajectory_path": trajectory,
                "trajectory_sha256": sha,
                "step_id": step_id,
            })
            if target["trajectory_id"] != trajectory_id:
                raise RuntimeError(f"step/hash collision across trajectories: {key}")
            target["task_ids"].add(str(row.get("task_id") or ""))
            target["backends"].add(backend)
    return targets


def hook_health(url: str, model: str, probe_kind: str, required_tp: int) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{url.rstrip('/')}/health", timeout=10) as response:
        health = json.loads(response.read().decode("utf-8"))
    observed_model = str(health.get("model") or "")
    observed_identity = str(Path(observed_model).resolve()) if Path(observed_model).is_absolute() else observed_model
    expected_identity = str(Path(model).resolve()) if Path(model).is_absolute() else model
    if not (
        health.get("status") == "ok"
        and health.get("model_loaded") is True
        and health.get("service") == "mica-real-mi-hook"
        and health.get("evidence") == "direct_model_internal"
        and health.get("probe") == probe_kind
        and observed_identity == expected_identity
        and int(health.get("tensor_parallel_size") or 1) == required_tp
    ):
        raise RuntimeError(f"direct hook identity preflight failed: {health!r}")
    return health


def initialize_hidden_train_baseline(
    probe: HiddenStateProbe,
    *,
    candidates_path: Path,
    trajectories_dir: Path,
    staging_dir: Path,
) -> dict:
    """Fit hidden-state norm statistics using frozen train observations only."""
    candidates = read_jsonl(candidates_path)
    candidate_counts = Counter(
        (str(row.get("task_id") or ""), str(row.get("step_id") or ""))
        for row in candidates
    )
    wanted = set(candidate_counts)
    if not wanted:
        raise RuntimeError("hidden-state calibration candidate list is empty")
    step_paths: dict[tuple[str, str], Path] = {}
    step_prompts: dict[tuple[str, str], str] = {}
    for path in sorted(trajectories_dir.glob("*.jsonl")):
        meta, steps = TrajectoryRecorder.load(str(path))
        for step in steps:
            key = (str(meta.task_id), str(step.step_id))
            if key in wanted:
                prompt = probe._build_prompt(meta, steps, step)
                prior_prompt = step_prompts.setdefault(key, prompt)
                if prior_prompt != prompt:
                    raise RuntimeError(
                        "train calibration step has different model prompts across "
                        f"duplicate trajectory exports: {key}"
                    )
                step_paths.setdefault(key, path.resolve())
    missing_paths = sorted(wanted - set(step_paths))
    if missing_paths:
        raise RuntimeError(
            f"train hidden-state baseline lacks {len(missing_paths)} trajectories: "
            f"{missing_paths[:5]}"
        )
    rows_path = staging_dir / "hidden_train_baseline.jsonl"
    existing: dict[tuple[str, str], dict] = {}
    if rows_path.is_file():
        for row in read_jsonl(rows_path):
            key = (str(row.get("task_id") or ""), str(row.get("step_id") or ""))
            if not all(key) or key in existing:
                raise RuntimeError(f"invalid duplicate hidden baseline row: {key!r}")
            existing[key] = row
    with rows_path.open("a", encoding="utf-8") as stream:
        for position, key in enumerate(sorted(wanted - set(existing)), 1):
            task_id, step_id = key
            path = step_paths[key]
            result = probe.analyze(step_id, str(path), layers=[8, 16, 24])
            if not result.success or result.metrics.get("_source") != "direct_hidden_state_hook":
                raise RuntimeError(
                    f"direct hidden train calibration failed at {step_id}: {result.error!r}"
                )
            row = {
                "task_id": task_id,
                "step_id": step_id,
                "trajectory_sha256": file_sha256(path),
                "layer_norms": result.metrics.get("layer_norms") or {},
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            existing[key] = row
            print(f"[hidden train {position}/{len(wanted)}] {task_id} {step_id}")
    by_layer: dict[int, list[float]] = {8: [], 16: [], 24: []}
    for key, row in existing.items():
        for layer, value in (row.get("layer_norms") or {}).items():
            layer_number = int(layer)
            if layer_number in by_layer:
                by_layer[layer_number].extend(
                    [float(value)] * candidate_counts[key]
                )
    if any(len(values) != len(candidates) for values in by_layer.values()):
        raise RuntimeError("hidden train baseline did not return every requested layer")
    means = {layer: statistics.fmean(values) for layer, values in by_layer.items()}
    stds = {
        layer: max(statistics.pstdev(values), 1e-6)
        for layer, values in by_layer.items()
    }
    probe._baseline_mean = means
    probe._baseline_std = stds
    summary = {
        "split": "train",
        "observation_count": len(candidates),
        "unique_step_count": len(wanted),
        "heldout_test_observation_count": 0,
        "candidate_source": str(candidates_path.resolve()),
        "candidate_source_sha256": file_sha256(candidates_path),
        "layer_mean": means,
        "layer_std": stds,
        "rows_sha256": file_sha256(rows_path),
    }
    atomic_write(
        staging_dir / "hidden_train_baseline.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )
    return summary


def collect(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    output = Path(args.output_dir).resolve()
    staging = output / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    probe_class, probe_type, expected_source = PROBES[args.probe]
    health = hook_health(
        args.hook_url,
        args.model,
        "attention" if args.probe == "attention" else "hidden_state",
        args.required_tp,
    )
    targets = expected_targets(source)
    partial = staging / f"{args.probe}.jsonl"
    existing: dict[tuple[str, str], dict] = {}
    if partial.is_file():
        for row in read_jsonl(partial):
            key = (str(row["step_id"]), str(row["trajectory_sha256"]))
            if key in existing:
                raise RuntimeError(f"duplicate staging row in {partial}: {key}")
            existing[key] = row
    probe_config = {
        "require_direct_internal_hooks": True,
        "attn_hook_server_url": args.hook_url if args.probe == "attention" else "",
        "hs_hook_server_url": args.hook_url if args.probe == "hidden_states" else "",
    }
    probe = probe_class(hook_dir="", model_name=args.model, config=probe_config)
    hidden_baseline = None
    if args.probe == "hidden_states":
        if not args.hidden_baseline_candidates or not args.hidden_baseline_trajectories:
            raise RuntimeError(
                "hidden-state collection requires frozen train baseline candidates/trajectories"
            )
        hidden_baseline = initialize_hidden_train_baseline(
            probe,
            candidates_path=Path(args.hidden_baseline_candidates).resolve(),
            trajectories_dir=Path(args.hidden_baseline_trajectories).resolve(),
            staging_dir=staging,
        )
    missing = [key for key in sorted(targets) if key not in existing]
    print(f"{args.probe}: cached={len(existing)} missing={len(missing)} total={len(targets)}")
    with partial.open("a", encoding="utf-8") as stream:
        for position, key in enumerate(missing, 1):
            target = targets[key]
            result = probe.analyze(
                target["step_id"], str(target["trajectory_path"])
            )
            if not result.success or result.metrics.get("_source") != expected_source:
                raise RuntimeError(
                    f"direct {args.probe} probe failed for {key}: "
                    f"error={result.error!r} metrics={result.metrics!r}"
                )
            row = {
                "schema_version": 1,
                "probe_type": probe_type,
                "step_id": target["step_id"],
                "trajectory_id": target["trajectory_id"],
                "trajectory_sha256": target["trajectory_sha256"],
                "task_ids": sorted(target["task_ids"]),
                "locator_backends": sorted(target["backends"]),
                "model": str(Path(args.model).resolve()),
                "metrics": result.metrics,
                "hook_identity": {
                    key: health.get(key)
                    for key in (
                        "service", "evidence", "probe", "model", "model_type",
                        "probe_config_sha256", "probe_layers", "probe_heads",
                        "tensor_parallel_size",
                    )
                },
                "hidden_train_baseline": hidden_baseline,
                "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"[{position}/{len(missing)}] {target['trajectory_id']} {target['step_id']}")


def atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def finalize(args: argparse.Namespace) -> None:
    source = Path(args.source_root).resolve()
    output = Path(args.output_dir).resolve()
    targets = expected_targets(source)
    rows: list[dict] = []
    for probe, (_, probe_type, expected_source) in PROBES.items():
        partial = output / "staging" / f"{probe}.jsonl"
        if not partial.is_file():
            raise RuntimeError(f"missing probe staging file: {partial}")
        by_key = {
            (str(row["step_id"]), str(row["trajectory_sha256"])): row
            for row in read_jsonl(partial)
        }
        missing = sorted(set(targets) - set(by_key))
        unexpected = sorted(set(by_key) - set(targets))
        if missing or unexpected:
            raise RuntimeError(
                f"{probe} coverage mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        for key in sorted(by_key):
            row = by_key[key]
            if row.get("probe_type") != probe_type or (row.get("metrics") or {}).get("_source") != expected_source:
                raise RuntimeError(f"invalid direct evidence row for {probe}: {key}")
            if str(Path(str(row.get("model") or "")).resolve()) != str(Path(args.model).resolve()):
                raise RuntimeError(f"model mismatch in {probe} row: {key}")
            rows.append(row)
    rows.sort(key=lambda row: (
        str(row["probe_type"]), str(row["trajectory_sha256"]), str(row["step_id"])
    ))
    output.mkdir(parents=True, exist_ok=True)
    results = output / "results.jsonl"
    atomic_write(
        results,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )
    manifest = {
        "schema_version": 1,
        "frozen": True,
        "model": str(Path(args.model).resolve()),
        "source_root": str(source),
        "source_diagnosis_sha256": {
            "agentracer": file_sha256(source / "diagnoses/agenttracer/results.jsonl"),
            "llmjudge": file_sha256(source / "diagnoses/llm_judge/results.jsonl"),
        },
        "locator_target_count": len(targets),
        "record_count": len(rows),
        "probe_counts": {
            probe_type: sum(row["probe_type"] == probe_type for row in rows)
            for _, probe_type, _ in PROBES.values()
        },
        "results_sha256": file_sha256(results),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "contract": (
            "same-model direct HookLLM evidence keyed by immutable locator step "
            "and trajectory content hash; cache cannot select or alter error_step"
        ),
    }
    hidden_baseline_path = output / "staging/hidden_train_baseline.json"
    if not hidden_baseline_path.is_file():
        raise RuntimeError("missing frozen-train hidden-state baseline summary")
    hidden_baseline = json.loads(hidden_baseline_path.read_text(encoding="utf-8"))
    if (
        hidden_baseline.get("split") != "train"
        or int(hidden_baseline.get("heldout_test_observation_count", -1)) != 0
    ):
        raise RuntimeError("hidden-state baseline is not train-only")
    manifest["hidden_train_baseline"] = hidden_baseline
    manifest_path = output / "manifest.json"
    atomic_write(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    for path in (results, manifest_path):
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    validate_frozen_probe_cache(output, model_name=args.model)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("collect", "finalize"))
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--probe", choices=tuple(PROBES))
    parser.add_argument("--hook-url", default="")
    parser.add_argument("--required-tp", type=int, default=2)
    parser.add_argument("--hidden-baseline-candidates")
    parser.add_argument("--hidden-baseline-trajectories")
    args = parser.parse_args()
    if args.command == "collect":
        if not args.probe or not args.hook_url:
            parser.error("collect requires --probe and --hook-url")
        collect(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
