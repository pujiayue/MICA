#!/usr/bin/env python3
"""Continuously run CA-model generalization experiments on baseline-unresolved cases."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
MICA = ROOT / "mica_project"
EVAL_ROOT = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_incremental_eval"
DEFAULT_MODELS = [
    {"tag": "kimi_k27_code_ca", "model": "kimi-k2.7-code", "no_thinking": False},
    {"tag": "glm51_ca", "model": "glm-5.1", "no_thinking": False},
]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def baseline_unresolved_ids() -> list[str]:
    ids: list[str] = []
    for path in sorted(EVAL_ROOT.glob("*/status.json")):
        data = read_json(path, {})
        if data.get("status") == "unresolved" and isinstance(data.get("instance_id"), str):
            ids.append(data["instance_id"])
    return ids


def first_task_id(path: Path) -> str | None:
    try:
        first = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        task_id = json.loads(first).get("task_id")
        return task_id if isinstance(task_id, str) else None
    except Exception:
        return None


def prepare_configs(work_dir: Path, models: list[dict[str, Any]]) -> dict[str, Path]:
    config_dir = work_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    base_qwen = yaml.safe_load((MICA / "experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml").read_text())
    external_src = yaml.safe_load((MICA / "experiments/final_3layer/config_ca_deepseek.yaml").read_text())
    global_cfg = yaml.safe_load((MICA / "config.yaml").read_text())
    locator_strong = global_cfg["llm"]["locator_strong"]

    configs: dict[str, Path] = {}
    for item in models:
        cfg = dict(base_qwen)
        cfg["llm"] = dict(base_qwen["llm"])
        critical = dict(external_src["llm"]["critical_agent"])
        critical["model"] = item["model"]
        critical["temperature"] = 0.0
        critical["enable_thinking"] = True
        cfg["llm"]["critical_agent"] = critical
        cfg["llm"]["locator_strong"] = dict(locator_strong)
        out = config_dir / f"{item['tag']}.yaml"
        out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False), encoding="utf-8")
        configs[item["tag"]] = out
    return configs


def export_and_link(ids: list[str], export_dir: Path, link_dir: Path, task_file: Path) -> None:
    write_json(task_file, ids)
    if not ids:
        return

    export_dir.mkdir(parents=True, exist_ok=True)
    link_dir.mkdir(parents=True, exist_ok=True)

    existing_ids = {
        task_id
        for fp in export_dir.glob("*.jsonl")
        for task_id in [first_task_id(fp)]
        if task_id in ids
    }
    missing_ids = [task_id for task_id in ids if task_id not in existing_ids]
    if missing_ids:
        missing_file = task_file.with_name("unresolved_missing_for_export.json")
        write_json(missing_file, missing_ids)
        cmd = [
            "python",
            str(ROOT / "openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py"),
            "--ids-file",
            str(missing_file),
            "--task-file",
            str(missing_file),
            "--out-dir",
            str(export_dir),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)

    latest: dict[str, Path] = {}
    for fp in export_dir.glob("*.jsonl"):
        task_id = first_task_id(fp)
        if task_id not in ids:
            continue
        old = latest.get(task_id)
        if old is None or fp.stat().st_mtime > old.stat().st_mtime:
            latest[task_id] = fp

    keep_names = set()
    for task_id in ids:
        src = latest.get(task_id)
        if src is None:
            raise RuntimeError(f"missing exported trajectory for {task_id}")
        link = link_dir / f"{safe_id(task_id)}.jsonl"
        keep_names.add(link.name)
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(src.resolve(), link)

    for link in link_dir.glob("*.jsonl"):
        if link.name not in keep_names:
            link.unlink()


def find_result(exp_tag: str, task_id: str) -> dict[str, Any] | None:
    candidates = sorted((MICA / "data/evaluation").glob(f"ca_rewind_{exp_tag}_*/results.jsonl"))
    for result_path in reversed(candidates):
        for line in result_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("task_id") == task_id:
                row["_result_path"] = str(result_path)
                return row
    return None


def state_counts(state: dict[str, Any], models: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    done = state.get("done", {})
    for item in models:
        tag = item["tag"]
        rows = [case_state.get(tag, {}) for case_state in done.values() if tag in case_state]
        success = sum(1 for row in rows if row.get("final_success") is True)
        failed = sum(1 for row in rows if row.get("final_success") is False)
        out[tag] = {"done": len(rows), "success": success, "failed": failed}
    return out


def run_case(
    python_bin: str,
    work_dir: Path,
    configs: dict[str, Path],
    link_dir: Path,
    case_id: str,
    item: dict[str, Any],
    max_rounds: int,
) -> dict[str, Any]:
    tag = item["tag"]
    safe_case = safe_id(case_id)
    run_stamp = work_dir.name.replace("ca_rewind_ca_model_generalization_", "", 1)
    exp_tag = f"e75_modelgen_{tag}_{safe_case}_{run_stamp}"
    case_task_file = work_dir / "case_taskfiles" / f"{safe_case}.json"
    write_json(case_task_file, [case_id])

    log_dir = MICA / "logs/ca_model_generalization_20260722"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{safe_case}_{tag}_{stamp()}.log"
    cmd = [
        python_bin,
        "scripts/run_ca_rewind_loop.py",
        "--config",
        str(configs[tag]),
        "--traj-dir",
        str(link_dir),
        "--task-file",
        str(case_task_file),
        "--skills-dir",
        "experiments/final_3layer/data/skills",
        "--memory-dir",
        str(work_dir / "memory" / tag),
        "--library",
        "data/skills/library_diverse.json",
        "--locator",
        "multi_candidate_mi",
        "--max-rounds",
        str(max_rounds),
        "--swebench-only",
        "--no-skill-evol",
        "--freeze-skills",
        "--exp-tag",
        exp_tag,
    ]
    if item.get("no_thinking"):
        cmd.append("--no-thinking")

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"===== START {now()} case={case_id} tag={tag} model={item['model']} =====\n")
        proc = subprocess.run(cmd, cwd=MICA, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"===== END {now()} rc={proc.returncode} =====\n")

    row = find_result(exp_tag, case_id) or {}
    return {
        "finished_at": now(),
        "returncode": proc.returncode,
        "model": item["model"],
        "exp_tag": exp_tag,
        "log_path": str(log_path),
        "result_path": row.get("_result_path"),
        "final_success": row.get("final_success") if row else None,
        "final_failure_reason": row.get("final_failure_reason") if row else None,
        "ca_analysis_failed": row.get("ca_analysis_failed") if row else None,
        "error": row.get("error") if row else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--run-stamp", default=None)
    parser.add_argument("--python-bin", default=None)
    parser.add_argument(
        "--models",
        default=",".join(item["tag"] for item in DEFAULT_MODELS),
        help="Comma-separated CA model tags to run, e.g. kimi_k27_code_ca or kimi_k27_code_ca,glm51_ca.",
    )
    args = parser.parse_args()

    python_bin = args.python_bin
    if not python_bin:
        python_bin = ".venv/bin/python" if (MICA / ".venv/bin/python").exists() else "python"

    requested_tags = {tag.strip() for tag in args.models.split(",") if tag.strip()}
    unknown_tags = requested_tags - {item["tag"] for item in DEFAULT_MODELS}
    if unknown_tags:
        raise SystemExit(f"unknown model tags: {sorted(unknown_tags)}")
    models = [item for item in DEFAULT_MODELS if item["tag"] in requested_tags]
    if not models:
        raise SystemExit("no CA models selected")

    run_stamp = args.run_stamp or stamp()
    work_dir = MICA / f"data/evaluation/ca_rewind_ca_model_generalization_{run_stamp}"
    export_dir = MICA / f"data/trajectories/official_qwen36_ca_model_generalization_exports_{run_stamp}"
    link_dir = MICA / f"data/trajectories/official_qwen36_ca_model_generalization_latest_{run_stamp}"
    task_file = work_dir / "unresolved_task_ids.json"
    state_file = work_dir / "state.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "case_taskfiles").mkdir(parents=True, exist_ok=True)

    configs = prepare_configs(work_dir, models)
    manifest = {
        "run_stamp": run_stamp,
        "models": models,
        "max_rounds": args.max_rounds,
        "work_dir": str(work_dir),
        "export_dir": str(export_dir),
        "link_dir": str(link_dir),
        "configs": {k: str(v) for k, v in configs.items()},
        "settings": {
            "locator": "multi_candidate_mi",
            "no_skill_evol": True,
            "freeze_skills": True,
            "library": "data/skills/library_diverse.json",
        },
    }
    write_json(work_dir / "manifest.json", manifest)

    while True:
        try:
            ids = baseline_unresolved_ids()
            export_and_link(ids, export_dir, link_dir, task_file)
            state = read_json(state_file, {"done": {}})
            state.setdefault("done", {})
            pending = []
            for case_id in ids:
                case_state = state["done"].setdefault(case_id, {})
                for item in models:
                    if item["tag"] not in case_state:
                        pending.append((case_id, item))

            print(
                f"[{now()}] unresolved={len(ids)} "
                f"counts={state_counts(state, models)} pending={len(pending)}",
                flush=True,
            )

            if pending:
                case_id, item = pending[0]
                print(f"[{now()}] launch case={case_id} tag={item['tag']} model={item['model']}", flush=True)
                result = run_case(python_bin, work_dir, configs, link_dir, case_id, item, args.max_rounds)
                state = read_json(state_file, {"done": {}})
                state.setdefault("done", {}).setdefault(case_id, {})[item["tag"]] = result
                write_json(state_file, state)
                print(f"[{now()}] done case={case_id} tag={item['tag']} result={result}", flush=True)
            else:
                write_json(state_file, state)

        except Exception as exc:
            print(f"[{now()}] watcher_error={type(exc).__name__}: {exc}", flush=True)

        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
