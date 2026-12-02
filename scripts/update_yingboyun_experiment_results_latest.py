#!/usr/bin/env python3
"""Regenerate the authoritative yingboyun experiment-results snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


CODE = Path("/root/MICA/code_ready")
EXPERIMENTS = Path("/root/data/mica_experiments")
BASELINE = EXPERIMENTS / "yingboyun_lite_official_eval"
COMPARISON = EXPERIMENTS / "yingboyun_lite_comparison_methods/gptoss20b"
QWEN_COMPARISON = EXPERIMENTS / "yingboyun_lite_comparison_methods/qwen35_4b"
QWEN_PROTOCOL_MANIFEST = QWEN_COMPARISON / "protocol_v2_manifest.json"
SKILLS = EXPERIMENTS / "yingboyun_lite_skills_training"
PIPELINE = EXPERIMENTS / "yingboyun_gptoss20b_skills_then_layers"
FORMAL = EXPERIMENTS / "yingboyun_gptoss20b_formal_layers"
QWEN_MICA = EXPERIMENTS / "yingboyun_qwen35_4b_mica_single_gpu"
QWEN_SKILLS = QWEN_MICA / "skills_training"
QWEN_FORMAL = QWEN_MICA / "formal_layers"
QWEN_MICA_PROTOCOL = QWEN_MICA / "PROTOCOL.json"
DOC = CODE / "docs/YINGBOYUN_EXPERIMENT_RESULTS_LATEST.md"
PERSISTENT_DOC = EXPERIMENTS / "YINGBOYUN_EXPERIMENT_RESULTS_LATEST.md"
SNAPSHOT = EXPERIMENTS / "yingboyun_experiment_results_latest.json"


METHODS = {
    "AgentTracer v2": {
        "arm": "agenttracer_v2",
        "eval_model": "gptoss20b-agenttracer-v2-test106",
    },
    "LLM-as-Judge": {
        "arm": "llm_as_judge",
        "eval_model": "gptoss20b-llm-as-judge-test106",
    },
    "AdaMAST": {
        "arm": "adamast_inspired",
        "eval_model": "gptoss20b-adamast-inspired-test106",
    },
}

QWEN_METHODS = {
    "AgentTracer v2": {
        "arm": "agenttracer_v2",
        "eval_model": "qwen35-4b-agenttracer-v2-test75",
    },
    "LLM-as-Judge": {
        "arm": "llm_as_judge",
        "eval_model": "qwen35-4b-llm-as-judge-test75",
    },
    "AdaMAST": {
        "arm": "adamast_inspired",
        "eval_model": "qwen35-4b-adamast-inspired-test75",
    },
}


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(errors="replace"))


def load_jsonl(path: Path, key: str) -> tuple[dict[str, dict[str, Any]], int]:
    rows: dict[str, dict[str, Any]] = {}
    errors = 0
    if not path.is_file():
        return rows, errors
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rows[str(row.get(key) or "")] = row
        except (json.JSONDecodeError, TypeError):
            errors += 1
    return rows, errors


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text)
    temporary.replace(path)


def read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def percent(value: int, total: int) -> str:
    return f"{100.0 * value / total:.2f}%" if total else "—"


def generation_valid(row: dict[str, Any]) -> bool:
    if row.get("generation_error") or row.get("error"):
        return False
    if row.get("ca_analysis_failed"):
        return False
    if str(row.get("final_failure_reason") or "").lower() == "infrastructure":
        return False
    return not any(
        str(round_row.get("reflection_reason") or "").lower() == "infrastructure"
        for round_row in row.get("rounds") or []
        if isinstance(round_row, dict)
    )


def process_alive(pid_file: Path, expected: str) -> bool:
    try:
        pid = int(pid_file.read_text().strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return expected in cmdline


def matching_processes(needles: tuple[str, ...]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            command = proc.joinpath("cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (OSError, UnicodeDecodeError):
            continue
        if any(needle in command for needle in needles):
            matches.append({"pid": int(proc.name), "command": command.strip()})
    return sorted(matches, key=lambda row: row["pid"])


def collect_comparison(
    root: Path, methods: dict[str, dict[str, str]]
) -> dict[str, Any]:
    summary_path = root / "official_eval/evaluation/summary.json"
    predictions_path = root / "official_eval/predictions/manifest.json"
    frozen_manifest_path = root / "frozen/manifest.json"
    frozen_ids_path = root / "frozen/test_unresolved.json"
    train_ids_path = root / "frozen/train_unresolved.json"
    summary = load_json(summary_path, {})
    predictions = load_json(predictions_path, {})
    frozen_manifest = load_json(frozen_manifest_path, {})
    prediction_models = {
        row["model_name_or_path"]: row
        for row in predictions.get("methods", [])
    }
    method_rows: dict[str, Any] = {}
    for label, spec in methods.items():
        result_path = root / "arms" / spec["arm"] / "generation/results.jsonl"
        results, parse_errors = load_jsonl(result_path, "task_id")
        if spec["arm"] == "adamast_inspired":
            prediction_results, prediction_parse_errors = load_jsonl(
                root / "arms/adamast_inspired/generation/predictions.jsonl",
                "instance_id",
            )
            if not results:
                results = prediction_results
            parse_errors += prediction_parse_errors
        eval_row = summary.get("models", {}).get(spec["eval_model"], {})
        prediction_row = prediction_models.get(spec["eval_model"], {})
        status_root = root / "official_eval/evaluation/models" / spec["eval_model"] / "status"
        statuses = [load_json(path, {}) for path in status_root.glob("*.json")]
        method_rows[label] = {
            "arm": spec["arm"],
            "eval_model": spec["eval_model"],
            "generation_unique": len(results),
            "generation_valid": sum(generation_valid(row) for row in results.values()),
            "generation_local_success": sum(bool(row.get("final_success")) for row in results.values()),
            "generation_parse_errors": parse_errors,
            "nonempty_patches": int(prediction_row.get("nonempty_patches") or 0),
            "resolved": int(eval_row.get("resolved") or 0),
            "unresolved": int(eval_row.get("unresolved") or 0),
            "eval_error": int(eval_row.get("eval_error") or 0),
            "terminal": int(eval_row.get("terminal") or 0),
            "official_reports": sum(bool(row.get("official_test_spec_and_grading_completed")) for row in statuses),
            "empty_patches": sum(row.get("official_classification") == "empty_patch" for row in statuses),
            "user_normalized_patch_failures": sum(
                row.get("official_classification") == "patch_apply_failed_user_normalized_unresolved"
                for row in statuses
            ),
            "evidence_normalized_timeouts": sum(
                row.get("official_classification")
                == "fail_to_pass_failed_before_timeout_normalized_unresolved"
                for row in statuses
            ),
            "predictions_sha256": prediction_row.get("predictions_sha256", ""),
            "results": str(result_path),
        }
    return {
        "summary": summary,
        "summary_path": str(summary_path),
        "official_complete": (root / "official_eval/evaluation/OFFICIAL_COMPLETE").is_file(),
        "prediction_manifest": str(predictions_path),
        "frozen_manifest": str(frozen_manifest_path),
        "frozen_test_ids": len(load_json(frozen_ids_path, [])),
        "frozen_train_ids": len(load_json(train_ids_path, [])),
        "frozen_test_file_sha256": sha256(frozen_ids_path),
        "frozen": frozen_manifest,
        "methods": method_rows,
    }


def collect() -> dict[str, Any]:
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    baseline_summary_path = BASELINE / "evaluation/summary.json"
    baseline_predictions_path = BASELINE / "predictions/manifest.json"
    baseline_summary = load_json(baseline_summary_path, {})
    baseline_predictions = load_json(baseline_predictions_path, {})
    baseline_prediction_models = {
        row["model_name_or_path"]: row
        for row in baseline_predictions.get("models", [])
    }

    comparison = collect_comparison(COMPARISON, METHODS)
    qwen_comparison = collect_comparison(QWEN_COMPARISON, QWEN_METHODS)
    qwen_protocol = load_json(QWEN_PROTOCOL_MANIFEST, {})

    skills_status_path = SKILLS / "supervisor.status"
    skills_status = read_key_values(skills_status_path)
    pipeline_status_path = PIPELINE / "supervisor.status"
    pipeline_status = read_key_values(pipeline_status_path)
    formal_status_path = FORMAL / "supervisor.status"
    formal_status = read_key_values(formal_status_path)
    skills_artifacts = [
        path
        for path in SKILLS.rglob("*")
        if path.is_file()
        and path.name
        not in {
            "supervisor.status",
            "supervisor.pid",
            "supervisor.lock",
            "ensure.log",
            "ensure.pid",
            "ensure.lock",
        }
    ]

    # These paths contain historical implementations. Keep the storage layout,
    # but publish them only under the old_L1/old_L2/old_L3 result namespace.
    formal_specs = {
        "old_L1": {
            "storage_method_id": "formal_l1",
            "selected": 106,
            "results": FORMAL / "formal_l1/generation/results.jsonl",
            "official": FORMAL / "formal_l1/official_eval/evaluation/summary.json",
            "model": "gptoss20b-formal-l1-test106",
        },
        "old_L2": {
            "storage_method_id": "formal_l2",
            "selected": 150,
            "results": FORMAL / "formal_online/predictions/gptoss20b-formal-l2-test150/results.jsonl",
            "official": FORMAL / "formal_online/official_eval/evaluation/summary.json",
            "model": "gptoss20b-formal-l2-test150",
        },
        "old_L3": {
            "storage_method_id": "formal_l3",
            "selected": 150,
            "results": FORMAL / "formal_online/predictions/gptoss20b-formal-l3-test150/results.jsonl",
            "official": FORMAL / "formal_online/official_eval/evaluation/summary.json",
            "model": "gptoss20b-formal-l3-test150",
        },
    }
    formal_rows: dict[str, Any] = {}
    for method, spec in formal_specs.items():
        rows, parse_errors = load_jsonl(spec["results"], "task_id")
        if method == "old_L1":
            generated = sum(generation_valid(row) for row in rows.values())
            local_success = sum(bool(row.get("final_success")) for row in rows.values())
        else:
            generated = sum(row.get("generation_complete") is True for row in rows.values())
            local_success = sum(bool(row.get("runner_finished")) for row in rows.values())
        official = load_json(spec["official"], {}).get("models", {}).get(spec["model"], {})
        formal_rows[method] = {
            "display_name": method,
            "storage_method_id": spec["storage_method_id"],
            "selected": spec["selected"],
            "generated": generated,
            "local_success": local_success,
            "parse_errors": parse_errors,
            "terminal": int(official.get("terminal") or 0),
            "resolved": int(official.get("resolved") or 0),
            "unresolved": int(official.get("unresolved") or 0),
            "eval_error": int(official.get("eval_error") or 0),
            "results": str(spec["results"]),
            "official_summary": str(spec["official"]),
        }

    qwen_pipeline_status_path = QWEN_MICA / "supervisor.status"
    qwen_pipeline_status = read_key_values(qwen_pipeline_status_path)
    qwen_skills_status_path = QWEN_SKILLS / "supervisor.status"
    qwen_skills_status = read_key_values(qwen_skills_status_path)
    qwen_formal_status_path = QWEN_FORMAL / "supervisor.status"
    qwen_formal_status = read_key_values(qwen_formal_status_path)
    qwen_skills_artifacts = [
        path
        for path in QWEN_SKILLS.rglob("*")
        if path.is_file()
        and path.name
        not in {
            "supervisor.status",
            "supervisor.pid",
            "supervisor.lock",
            "supervisor.v2.lock",
        }
    ]
    qwen_formal_specs = {
        "old_L1": {
            "storage_method_id": "formal_l1",
            "selected": 75,
            "results": QWEN_FORMAL / "formal_l1/generation/results.jsonl",
            "official": QWEN_FORMAL / "formal_l1/official_eval/evaluation/summary.json",
            "model": "qwen35-4b-formal-l1-test75",
        },
        "old_L2": {
            "storage_method_id": "formal_l2",
            "selected": 150,
            "results": QWEN_FORMAL / "formal_online/predictions/qwen35-4b-formal-l2-test150/results.jsonl",
            "official": QWEN_FORMAL / "formal_online/official_eval/evaluation/summary.json",
            "model": "qwen35-4b-formal-l2-test150",
        },
        "old_L3": {
            "storage_method_id": "formal_l3",
            "selected": 150,
            "results": QWEN_FORMAL / "formal_online/predictions/qwen35-4b-formal-l3-test150/results.jsonl",
            "official": QWEN_FORMAL / "formal_online/official_eval/evaluation/summary.json",
            "model": "qwen35-4b-formal-l3-test150",
        },
    }
    qwen_formal_rows: dict[str, Any] = {}
    for method, spec in qwen_formal_specs.items():
        rows, parse_errors = load_jsonl(spec["results"], "task_id")
        if method == "old_L1":
            generated = sum(generation_valid(row) for row in rows.values())
            local_success = sum(bool(row.get("final_success")) for row in rows.values())
        else:
            generated = sum(row.get("generation_complete") is True for row in rows.values())
            local_success = sum(bool(row.get("runner_finished")) for row in rows.values())
        official = load_json(spec["official"], {}).get("models", {}).get(spec["model"], {})
        qwen_formal_rows[method] = {
            "display_name": method,
            "storage_method_id": spec["storage_method_id"],
            "selected": spec["selected"],
            "generated": generated,
            "local_success": local_success,
            "parse_errors": parse_errors,
            "terminal": int(official.get("terminal") or 0),
            "resolved": int(official.get("resolved") or 0),
            "unresolved": int(official.get("unresolved") or 0),
            "eval_error": int(official.get("eval_error") or 0),
            "results": str(spec["results"]),
            "official_summary": str(spec["official"]),
        }

    baseline_models = baseline_summary.get("models", {})
    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "dataset": "SWE-bench_Lite",
        "baseline": {
            "summary": baseline_summary,
            "summary_path": str(baseline_summary_path),
            "official_complete": (BASELINE / "evaluation/OFFICIAL_COMPLETE").is_file(),
            "prediction_manifest": str(baseline_predictions_path),
            "prediction_models": baseline_prediction_models,
        },
        "comparison": comparison,
        "qwen_comparison": qwen_comparison,
        "qwen_protocol": qwen_protocol,
        "gptoss_pipeline": {
            "status": pipeline_status,
            "status_path": str(pipeline_status_path),
            "supervisor_alive": process_alive(
                PIPELINE / "supervisor.pid", "gptoss_skills_then_layers"
            ),
        },
        "gptoss_formal": {
            "status": formal_status,
            "status_path": str(formal_status_path),
            "supervisor_alive": process_alive(
                FORMAL / "supervisor.pid", "gptoss_formal_layers"
            ),
            "methods": formal_rows,
        },
        "qwen_mica_pipeline": {
            "status": qwen_pipeline_status,
            "status_path": str(qwen_pipeline_status_path),
            "supervisor_alive": process_alive(
                QWEN_MICA / "supervisor.pid", "qwen35_4b_skills_then_layers"
            ),
            "protocol": load_json(QWEN_MICA_PROTOCOL, {}),
        },
        "qwen_mica_skills": {
            "status": qwen_skills_status,
            "status_path": str(qwen_skills_status_path),
            "supervisor_alive": process_alive(
                QWEN_SKILLS / "supervisor.pid", "skills_training"
            ),
            "artifact_count": len(qwen_skills_artifacts),
        },
        "qwen_mica_formal": {
            "status": qwen_formal_status,
            "status_path": str(qwen_formal_status_path),
            "supervisor_alive": process_alive(
                QWEN_FORMAL / "supervisor.pid", "qwen35_4b_formal_layers"
            ),
            "methods": qwen_formal_rows,
        },
        "pending": {
            "skills_training": {
                "latest_status": skills_status,
                "supervisor_alive": process_alive(
                    SKILLS / "supervisor.pid", "skills_training"
                ),
                "artifact_count": len(skills_artifacts),
                "status_path": str(skills_status_path),
            },
            "gptoss_old_L1": formal_rows["old_L1"],
            "gptoss_old_L2": formal_rows["old_L2"],
            "gptoss_old_L3": formal_rows["old_L3"],
            "qwen35_4b_comparison_methods": (
                "official_complete" if qwen_comparison["official_complete"]
                else "running_or_pending_official_eval"
            ),
        },
        "infrastructure": {
            "mounted_gpu_count": len(
                list(Path("/proc/driver/nvidia/gpus").glob("*"))
            ),
            "active_experiment_processes": matching_processes(
                (
                    "run_ca_rewind_loop.py",
                    "run_yingboyun_comparison_official_eval.py",
                    "run_yingboyun_lite_official_eval.py",
                    "supervise_yingboyun_lite_skills_training.sh",
                    "watch_yingboyun_qwen35_4b_comparisons.sh",
                    "supervise_yingboyun_gptoss_skills_then_layers.sh",
                    "supervise_yingboyun_gptoss_formal_layers.sh",
                    "supervise_yingboyun_qwen35_4b_skills_then_layers.sh",
                    "supervise_yingboyun_qwen35_4b_formal_layers.sh",
                    "watch_yingboyun_qwen35_4b_mica_single_gpu.sh",
                    "vllm serve /root/data/gpt-oss-20b",
                    "mica_worker_",
                    "vllm serve /root/data/models/Qwen3.5-4B",
                    "phase_b_adaptive_taxonomy_monitor.py",
                    "build_adaptive_failure_taxonomy.py",
                )
            ),
            "official_image_manifest_rows": max(
                0,
                len(
                    (
                        CODE / "data/swebench_lite_image_manifest.tsv"
                    ).read_text(errors="replace").splitlines()
                )
                - 1,
            ),
            "server_verified_archives": len(
                list(
                    Path("/root/data/swebench_lite_official_images").glob(
                        "*.server_verified.sha256"
                    )
                )
            ),
            "storage_root": "/root/data",
        },
        "source_hashes": {
            "baseline_summary": sha256(baseline_summary_path),
            "baseline_predictions": sha256(baseline_predictions_path),
            "comparison_summary": sha256(Path(comparison["summary_path"])),
            "comparison_predictions": sha256(Path(comparison["prediction_manifest"])),
            "frozen_manifest": sha256(Path(comparison["frozen_manifest"])),
            "qwen_comparison_summary": sha256(Path(qwen_comparison["summary_path"])),
            "qwen_comparison_predictions": sha256(Path(qwen_comparison["prediction_manifest"])),
            "qwen_frozen_manifest": sha256(Path(qwen_comparison["frozen_manifest"])),
            "qwen_protocol_manifest": sha256(QWEN_PROTOCOL_MANIFEST),
            "qwen_mica_protocol": sha256(QWEN_MICA_PROTOCOL),
        },
    }
    # Keep a compact, explicit duplicate for rendering and downstream checks.
    snapshot["baseline"]["models"] = baseline_models
    return snapshot


def render(snapshot: dict[str, Any]) -> str:
    baseline = snapshot["baseline"]
    comparison = snapshot["comparison"]
    qwen_comparison = snapshot["qwen_comparison"]
    qwen_protocol = snapshot.get("qwen_protocol", {})
    pipeline = snapshot.get("gptoss_pipeline", {})
    formal = snapshot.get("gptoss_formal", {})
    qwen_mica_pipeline = snapshot.get("qwen_mica_pipeline", {})
    qwen_mica_skills = snapshot.get("qwen_mica_skills", {})
    qwen_mica_formal = snapshot.get("qwen_mica_formal", {})
    frozen = comparison["frozen"]
    pending = snapshot["pending"]
    infrastructure = snapshot["infrastructure"]
    active_processes = infrastructure["active_experiment_processes"]
    runtime_line = (
        f"当前挂载 GPU 数={infrastructure['mounted_gpu_count']}，检测到 "
        f"{len(active_processes)} 个已知实验进程"
        if active_processes or infrastructure["mounted_gpu_count"]
        else "当前未挂载 GPU，且未检测到运行中的已知实验进程"
    )
    lines = [
        "# Yingboyun 最新实验数据记录",
        "",
        f"> 自动更新时间：{snapshot['generated_at']}（Asia/Shanghai）  ",
        "> 本文档由权威 `summary.json`、逐 case `status`、生成 `results.jsonl` 和冻结 `manifest` 自动汇总；不得手工填写实验数字。",
        "",
        "## 当前结论",
        "",
        "- GPTOSS-20B 与 Qwen3.5-4B 的 SWE-bench Lite 300-case Act baseline 已完成官方二元评估。",
        "- GPTOSS-20B 的 AgentTracer v2、LLM-as-Judge、AdaMAST 已在冻结的 106 个 baseline-official-unresolved 测试 case 上完成生成与官方评估。",
        f"- Qwen3.5-4B 三组对比实验：冻结可回放 test={qwen_comparison['frozen_test_ids']}，官方评估完成={str(qwen_comparison['official_complete']).lower()}。",
        f"- {runtime_line}；GPTOSS 后续自动链路状态=`{pipeline.get('status', {}).get('phase', 'missing')}`，监督进程存活={str(pipeline.get('supervisor_alive', False)).lower()}。",
        f"- Qwen3.5-4B 历史 MICA 链路状态=`{qwen_mica_pipeline.get('status', {}).get('phase', 'missing')}`，监督进程存活={str(qwen_mica_pipeline.get('supervisor_alive', False)).lower()}；现有产物只能标记为 old_L1/old_L2/old_L3。",
        "",
        "## Act baseline：SWE-bench Lite full 300",
        "",
        "| 模型 | 官方终态 | Resolved | Unresolved | Eval error | 通过率 | 失败重跑预测 | 空 patch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, label in (
        ("gptoss20b-act-baseline-final", "GPTOSS-20B"),
        ("qwen35-4b-act-baseline-final", "Qwen3.5-4B"),
    ):
        row = baseline.get("models", {}).get(model, {})
        pred = baseline.get("prediction_models", {}).get(model, {})
        lines.append(
            f"| {label} | {row.get('terminal', 0)}/300 | {row.get('resolved', 0)} | "
            f"{row.get('unresolved', 0)} | {row.get('eval_error', 0)} | "
            f"{percent(int(row.get('resolved', 0)), 300)} | "
            f"{pred.get('rerun_predictions_used', 0)} | {pred.get('empty_patch', 0)} |"
        )

    lines += [
        "",
        "官方评估使用 BuildKit transport、官方 instance image、SWE-bench TestSpec 与 grading；两模型均有 `OFFICIAL_COMPLETE`。",
        "",
        "## GPTOSS-20B 三种对比方法：冻结 test106",
        "",
        "| 方法 | 生成有效 | 本地成功 | 非空 patch | 官方终态 | Resolved | Unresolved | Eval error | 恢复率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in METHODS:
        row = comparison["methods"][label]
        lines.append(
            f"| {label} | {row['generation_valid']}/{row['generation_unique']} | "
            f"{row['generation_local_success']} | {row['nonempty_patches']} | "
            f"{row['terminal']}/106 | {row['resolved']} | {row['unresolved']} | "
            f"{row['eval_error']} | {percent(row['resolved'], 106)} |"
        )
    lines += [
        "",
        "说明：",
        "",
        "- 对比方法分母是冻结 test150 中 GPTOSS baseline 当时官方 unresolved 且有轨迹的 106 条，不是 full300；恢复率不可与 full300 baseline 通过率直接相加。",
        "- `scikit-learn__scikit-learn-25500` 的 AgentTracer 最终 patch 确定性应用失败。按用户 2026-09-02 的明确口径记为 unresolved；原始 eval_error、三次 BuildKit 证据和人工归一化 decision 均保留在 `official_eval/evaluation/manual_overrides/`。",
        "- 本地成功数来自生成 runner；论文主结果以官方 resolved/unresolved 为准。",
        "",
        "## Qwen3.5-4B 三种对比方法：冻结 test75",
        "",
        "| 方法 | 生成有效 | 本地成功 | 非空 patch | 官方终态 | Resolved | Unresolved | Eval error | 恢复率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in QWEN_METHODS:
        row = qwen_comparison["methods"][label]
        lines.append(
            f"| {label} | {row['generation_valid']}/{row['generation_unique']} | "
            f"{row['generation_local_success']} | {row['nonempty_patches']} | "
            f"{row['terminal']}/75 | {row['resolved']} | {row['unresolved']} | "
            f"{row['eval_error']} | {percent(row['resolved'], 75)} |"
        )
    qwen_frozen = qwen_comparison["frozen"]
    boundary = qwen_protocol.get("cutover_boundary", {})
    settings = qwen_protocol.get("effective_settings", {})
    supervision = qwen_protocol.get("supervision", {})
    lines += [
        "",
        f"说明：Qwen test150 有 {qwen_frozen.get('test_unresolved_official', '—')} 个 baseline 官方 unresolved；其中 {qwen_frozen.get('test_unresolved_with_trajectory', '—')} 个有可定位、可回放轨迹并进入三方法共同分母。`sympy__sympy-13895` 是 terminal generation failure/空 patch，无动作轨迹，作为显式排除项保留在冻结 manifest 中。",
        "- AdaMAST 的 `sympy__sympy-19254` 官方补丁已应用，但连续三次评测均在 1800 秒超时前明确失败 FAIL_TO_PASS 测试；因此按确定性测试证据保守记为 unresolved。原始 eval_error、三次 BuildKit 输出和归一化 decision 均保留在 `official_eval/evaluation/manual_overrides/`，且不伪报 official grading 已完整结束。",
        "",
        "### Qwen 剩余 case 协议修订 v2（2026-09-03）",
        "",
        f"- 用户决定：保留已完成结果、不从头重跑；GPTOSS-20B 不重跑。切换时 AgentTracer 有效完成={boundary.get('agenttracer_valid_completed', '—')}/75，LLM-as-Judge 有效完成={boundary.get('llm_as_judge_valid_completed', '—')}/75，AdaMAST={boundary.get('adamast_completed', '—')}/75。",
        f"- v2 仅作用于切换时未完成的 case；旧有效行 `{qwen_protocol.get('resume_compatible_validation_protocol', '—')}` 可断点继承，基础设施失败仍会重试。新结果标记为 `{qwen_protocol.get('new_validation_protocol', '—')}`。",
        f"- Act：max iterations={settings.get('act_max_iterations', '—')}，temperature={settings.get('act_temperature', '—')}，top_p={settings.get('act_top_p', '—')}，max tokens={settings.get('act_max_tokens', '—')}；condenser max_size={settings.get('condenser_max_size', '—')} / keep_first={settings.get('condenser_keep_first', '—')}。",
        f"- 诊断冻结复用且不重生成；诊断模型与 Act 相同=`{settings.get('model', '—')}`，reference/ground-truth patch 不提供。中间验证使用官方 TestSpec + grader；vLLM prefix cache={str(settings.get('prefix_cache_enabled', False)).lower()}。",
        f"- 定时监督 `{supervision.get('revision', '—')}`：每 {supervision.get('watch_interval_seconds', '—')} 秒检查；GPU 空闲触发={supervision.get('gpu_idle_trigger_seconds', '—')} 秒，日志停滞触发={supervision.get('runner_log_stale_seconds', '—')} 秒，普通/BuildKit 子命令上限={supervision.get('ordinary_child_runtime_limit_seconds', '—')}/{supervision.get('buildkit_validation_runtime_limit_seconds', '—')} 秒。",
        f"- 机器可读协议记录：`{QWEN_PROTOCOL_MANIFEST}`；说明文档：`{qwen_protocol.get('documentation', '—')}`。",
        "",
        "## GPTOSS-20B 冻结协议",
        "",
        f"- 数据集：`{frozen.get('dataset', 'SWE-bench_Lite')}`；冻结划分：`{frozen.get('frozen_split', 'test150')}`。",
        f"- test unresolved：{comparison['frozen_test_ids']}；train unresolved with trajectory：{comparison['frozen_train_ids']}；train/test overlap：{frozen.get('train_test_overlap', '—')}。",
        f"- Act：max iterations={frozen.get('act_max_iterations', '—')}，temperature={frozen.get('act_temperature', '—')}，top_p={frozen.get('act_top_p', '—')}。",
        f"- Feedback：temperature={frozen.get('feedback_temperature', '—')}，max recovery rounds={frozen.get('max_recovery_rounds', '—')}。",
        f"- 诊断复用且不重生成：{str(frozen.get('diagnoses_reused_without_regeneration', False)).lower()}；测试时提供 reference patch：{str(frozen.get('reference_patch_supplied', False)).lower()}。",
        f"- 冻结 test ID 文件 SHA256：`{comparison['frozen_test_file_sha256']}`。",
        "",
        "## 尚未完成或没有权威结果的实验",
        "",
        "| 实验 | 当前状态 | 证据 |",
        "|---|---|---|",
    ]
    skills = pending["skills_training"]
    skills_state = skills["latest_status"].get("state", "missing")
    lines += [
        "| 新 L1-AgentTracer / L1-LLMJudge | 待按新协议在 train/dev 运行并外部验证；无可继承的新结果 | `/root/MICA/code_ready/docs/9.17_meeting.md` |",
        "| 新 L2-AgentTracer / L2-LLMJudge | 待 K_L1_new 与分模型/数据集/阶段门控校准冻结后，按 prospective all-test 运行；无可继承的新结果 | `/root/MICA/code_ready/docs/9.17_meeting.md` |",
        "| 新 L3-AgentTracer / L3-LLMJudge | 待对应新 L2 和终局新 L1 组合实验；无可继承的新结果 | `/root/MICA/code_ready/docs/9.17_meeting.md` |",
        f"| Lite 冻结训练集 MICA skills 训练 | 状态 `{skills_state}`，artifact 文件数={skills['artifact_count']}，当前训练进程存活={str(skills['supervisor_alive']).lower()} | `{skills['status_path']}` |",
        f"| GPTOSS-20B old_L1（历史结果） | 生成 {formal.get('methods', {}).get('old_L1', {}).get('generated', 0)}/106；官方终态 {formal.get('methods', {}).get('old_L1', {}).get('terminal', 0)}/106 | `{formal.get('methods', {}).get('old_L1', {}).get('official_summary', '')}` |",
        f"| GPTOSS-20B old_L2（历史结果） | 生成 {formal.get('methods', {}).get('old_L2', {}).get('generated', 0)}/150；官方终态 {formal.get('methods', {}).get('old_L2', {}).get('terminal', 0)}/150 | `{formal.get('methods', {}).get('old_L2', {}).get('official_summary', '')}` |",
        f"| GPTOSS-20B old_L3（历史结果） | 生成 {formal.get('methods', {}).get('old_L3', {}).get('generated', 0)}/150；官方终态 {formal.get('methods', {}).get('old_L3', {}).get('terminal', 0)}/150 | `{formal.get('methods', {}).get('old_L3', {}).get('official_summary', '')}` |",
        f"| Qwen3.5-4B AgentTracer / LLM-as-Judge / AdaMAST | {'官方评估完成' if qwen_comparison['official_complete'] else '运行中/等待官方评估'} | `{qwen_comparison['frozen_manifest']}` |",
        f"| Qwen3.5-4B MICA skills 训练 | 状态 `{qwen_mica_skills.get('status', {}).get('phase', qwen_mica_skills.get('status', {}).get('state', 'missing'))}`，artifact 文件数={qwen_mica_skills.get('artifact_count', 0)}，训练进程存活={str(qwen_mica_skills.get('supervisor_alive', False)).lower()} | `{qwen_mica_skills.get('status_path', '')}` |",
        f"| Qwen3.5-4B old_L1（历史结果） | 生成 {qwen_mica_formal.get('methods', {}).get('old_L1', {}).get('generated', 0)}/75；官方终态 {qwen_mica_formal.get('methods', {}).get('old_L1', {}).get('terminal', 0)}/75 | `{qwen_mica_formal.get('methods', {}).get('old_L1', {}).get('official_summary', '')}` |",
        f"| Qwen3.5-4B old_L2（历史结果） | 生成 {qwen_mica_formal.get('methods', {}).get('old_L2', {}).get('generated', 0)}/150；官方终态 {qwen_mica_formal.get('methods', {}).get('old_L2', {}).get('terminal', 0)}/150 | `{qwen_mica_formal.get('methods', {}).get('old_L2', {}).get('official_summary', '')}` |",
        f"| Qwen3.5-4B old_L3（历史结果） | 生成 {qwen_mica_formal.get('methods', {}).get('old_L3', {}).get('generated', 0)}/150；官方终态 {qwen_mica_formal.get('methods', {}).get('old_L3', {}).get('terminal', 0)}/150 | `{qwen_mica_formal.get('methods', {}).get('old_L3', {}).get('official_summary', '')}` |",
        "",
        "## 权威产物与维护方式",
        "",
        f"- Baseline summary：`{baseline['summary_path']}`",
        f"- Comparison summary：`{comparison['summary_path']}`",
        f"- Comparison frozen manifest：`{comparison['frozen_manifest']}`",
        f"- Qwen comparison summary：`{qwen_comparison['summary_path']}`",
        f"- Qwen comparison frozen manifest：`{qwen_comparison['frozen_manifest']}`",
        f"- Qwen remaining-case protocol v2：`{QWEN_PROTOCOL_MANIFEST}`",
        f"- GPTOSS skills→L1/L2/L3 自动链路状态：`{pipeline.get('status_path', '')}`",
        f"- GPTOSS old_L1/old_L2/old_L3 历史状态：`{formal.get('status_path', '')}`",
        f"- Qwen3.5-4B MICA 单卡协议：`{QWEN_MICA_PROTOCOL}`",
        f"- Qwen3.5-4B skills→L1/L2/L3 自动链路状态：`{qwen_mica_pipeline.get('status_path', '')}`",
        f"- Qwen3.5-4B old_L1/old_L2/old_L3 历史状态：`{qwen_mica_formal.get('status_path', '')}`",
        f"- 机器可读快照：`{SNAPSHOT}`",
        f"- 持久化 Markdown 副本：`{PERSISTENT_DOC}`",
        "- 刷新命令：`python3 -S /root/MICA/code_ready/scripts/update_yingboyun_experiment_results_latest.py`",
        "",
        "每次实验生成或官方评估结束后必须运行刷新命令；文档中的 `generated_at` 与 `source_hashes` 用于确认是否为最新版。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    snapshot = collect()
    document = render(snapshot)
    atomic_write(SNAPSHOT, json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    atomic_write(DOC, document)
    atomic_write(PERSISTENT_DOC, document)
    print(
        json.dumps(
            {
                "generated_at": snapshot["generated_at"],
                "doc": str(DOC),
                "persistent_doc": str(PERSISTENT_DOC),
                "snapshot": str(SNAPSHOT),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
