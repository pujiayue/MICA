#!/usr/bin/env python3
"""Continuously run round-sensitivity CA Rewind jobs for every baseline-unresolved case."""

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
CA_TAGS = ("qwen36_ca",)
ROUNDS = (1, 3, 5)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def prepare_configs(work_dir: Path) -> dict[str, Path]:
    config_dir = work_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    base_qwen = yaml.safe_load((MICA / "experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml").read_text())
    deepseek_src = yaml.safe_load((MICA / "experiments/final_3layer/config_ca_deepseek.yaml").read_text())

    deepseek_cfg = dict(base_qwen)
    deepseek_cfg["llm"] = dict(base_qwen["llm"])
    deepseek_cfg["llm"]["critical_agent"] = dict(deepseek_src["llm"]["critical_agent"])
    deepseek_cfg["llm"]["critical_agent"]["enable_thinking"] = False

    qwen_path = config_dir / "qwen_8010_ca.yaml"
    deepseek_path = config_dir / "deepseek_ca_qwen_act_8010.yaml"
    qwen_path.write_text(yaml.safe_dump(base_qwen, sort_keys=False, allow_unicode=False), encoding="utf-8")
    deepseek_path.write_text(yaml.safe_dump(deepseek_cfg, sort_keys=False, allow_unicode=False), encoding="utf-8")
    return {"qwen36_ca": qwen_path, "deepseek_ca": deepseek_path}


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
        subprocess.run(
            [
                "python",
                str(ROOT / "openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py"),
                "--ids-file",
                str(missing_file),
                "--task-file",
                str(missing_file),
                "--out-dir",
                str(export_dir),
            ],
            cwd=ROOT,
            check=True,
        )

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


def maybe_existing_result(case_id: str, ca_tag: str, rounds: int) -> dict[str, Any] | None:
    patterns = [
        f"ca_rewind_e63_{ca_tag}_official_unresolved13_round_sensitivity_r{rounds}_*/results.jsonl",
        f"ca_rewind_e63_{ca_tag}_official_unresolved13_round_ablation_r{rounds}_*/results.jsonl",
    ]
    for pattern in patterns:
        for result_path in sorted((MICA / "data/evaluation").glob(pattern), reverse=True):
            for line in result_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("task_id") == case_id:
                    row["_result_path"] = str(result_path)
                    row["_seeded_from_existing"] = True
                    return row
    return None


def result_to_state(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "finished_at": now(),
        "returncode": 0,
        "result_path": row.get("_result_path"),
        "final_success": row.get("final_success"),
        "final_failure_reason": row.get("final_failure_reason"),
        "ca_analysis_failed": row.get("ca_analysis_failed"),
        "error": row.get("error"),
        "seeded_from_existing": row.get("_seeded_from_existing", False),
    }


def state_counts(state: dict[str, Any]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for ca_tag in CA_TAGS:
        for rounds in ROUNDS:
            key = f"{ca_tag}_r{rounds}"
            rows = [
                case_state.get(key, {})
                for case_state in state.get("done", {}).values()
                if key in case_state
            ]
            counts[key] = {
                "done": len(rows),
                "success": sum(1 for row in rows if row.get("final_success") is True),
                "failed": sum(1 for row in rows if row.get("final_success") is False),
            }
    return counts


def run_one(
    python_bin: str,
    work_dir: Path,
    configs: dict[str, Path],
    link_dir: Path,
    case_id: str,
    ca_tag: str,
    rounds: int,
) -> dict[str, Any]:
    safe_case = safe_id(case_id)
    run_stamp = work_dir.name.replace("ca_rewind_round_sensitivity_all_unresolved_", "", 1)
    exp_tag = f"e76_roundsens_{ca_tag}_r{rounds}_{safe_case}_{run_stamp}"
    case_task_file = work_dir / "case_taskfiles" / f"{safe_case}.json"
    write_json(case_task_file, [case_id])

    log_dir = MICA / "logs/ca_round_sensitivity_all_unresolved_20260723"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{safe_case}_{ca_tag}_r{rounds}_{stamp()}.log"
    cmd = [
        python_bin,
        "scripts/run_ca_rewind_loop.py",
        "--config",
        str(configs[ca_tag]),
        "--traj-dir",
        str(link_dir),
        "--task-file",
        str(case_task_file),
        "--skills-dir",
        "experiments/final_3layer/data/skills",
        "--memory-dir",
        str(work_dir / "memory" / f"{ca_tag}_r{rounds}"),
        "--library",
        "data/skills/library.json",
        "--locator",
        "direct_llm_v2",
        "--max-rounds",
        str(rounds),
        "--swebench-only",
        "--exp-tag",
        exp_tag,
    ]
    if ca_tag == "deepseek_ca":
        cmd.append("--no-thinking")

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"===== START {now()} case={case_id} ca={ca_tag} rounds={rounds} =====\n")
        proc = subprocess.run(cmd, cwd=MICA, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"===== END {now()} rc={proc.returncode} =====\n")

    row = find_result(exp_tag, case_id) or {}
    return {
        "finished_at": now(),
        "returncode": proc.returncode,
        "exp_tag": exp_tag,
        "log_path": str(log_path),
        "result_path": row.get("_result_path"),
        "final_success": row.get("final_success") if row else None,
        "final_failure_reason": row.get("final_failure_reason") if row else None,
        "ca_analysis_failed": row.get("ca_analysis_failed") if row else None,
        "error": row.get("error") if row else None,
    }


def seed_existing(state: dict[str, Any], ids: list[str]) -> int:
    seeded = 0
    for case_id in ids:
        case_state = state.setdefault("done", {}).setdefault(case_id, {})
        for ca_tag in CA_TAGS:
            for rounds in ROUNDS:
                key = f"{ca_tag}_r{rounds}"
                if key in case_state:
                    continue
                row = maybe_existing_result(case_id, ca_tag, rounds)
                if row:
                    case_state[key] = result_to_state(row)
                    seeded += 1
    return seeded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--run-stamp", default=None)
    parser.add_argument("--python-bin", default=None)
    args = parser.parse_args()

    python_bin = args.python_bin
    if not python_bin:
        python_bin = ".venv/bin/python" if (MICA / ".venv/bin/python").exists() else "python"

    run_stamp = args.run_stamp or stamp()
    work_dir = MICA / f"data/evaluation/ca_rewind_round_sensitivity_all_unresolved_{run_stamp}"
    export_dir = MICA / f"data/trajectories/official_qwen36_round_sensitivity_exports_{run_stamp}"
    link_dir = MICA / f"data/trajectories/official_qwen36_round_sensitivity_latest_{run_stamp}"
    task_file = work_dir / "unresolved_task_ids.json"
    state_file = work_dir / "state.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "case_taskfiles").mkdir(parents=True, exist_ok=True)

    configs = prepare_configs(work_dir)
    write_json(
        work_dir / "manifest.json",
        {
            "run_stamp": run_stamp,
            "ca_tags": CA_TAGS,
            "rounds": ROUNDS,
            "work_dir": str(work_dir),
            "export_dir": str(export_dir),
            "link_dir": str(link_dir),
            "configs": {key: str(value) for key, value in configs.items()},
            "settings": {
                "locator": "direct_llm_v2",
                "library": "data/skills/library.json",
                "skills_dir": "experiments/final_3layer/data/skills",
                "swebench_only": True,
                "deepseek_no_thinking": True,
            },
        },
    )

    while True:
        try:
            ids = baseline_unresolved_ids()
            export_and_link(ids, export_dir, link_dir, task_file)
            state = read_json(state_file, {"done": {}})
            state.setdefault("done", {})
            seeded = seed_existing(state, ids)
            pending = []
            for case_id in ids:
                case_state = state["done"].setdefault(case_id, {})
                for ca_tag in CA_TAGS:
                    for rounds in ROUNDS:
                        key = f"{ca_tag}_r{rounds}"
                        if key not in case_state:
                            pending.append((case_id, ca_tag, rounds))

            write_json(state_file, state)
            print(
                f"[{now()}] unresolved={len(ids)} seeded={seeded} "
                f"counts={state_counts(state)} pending={len(pending)}",
                flush=True,
            )

            if pending:
                case_id, ca_tag, rounds = pending[0]
                print(f"[{now()}] launch case={case_id} ca={ca_tag} rounds={rounds}", flush=True)
                result = run_one(python_bin, work_dir, configs, link_dir, case_id, ca_tag, rounds)
                state = read_json(state_file, {"done": {}})
                state.setdefault("done", {}).setdefault(case_id, {})[f"{ca_tag}_r{rounds}"] = result
                write_json(state_file, state)
                print(f"[{now()}] done case={case_id} ca={ca_tag} rounds={rounds} result={result}", flush=True)

        except Exception as exc:
            print(f"[{now()}] watcher_error={type(exc).__name__}: {exc}", flush=True)

        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
