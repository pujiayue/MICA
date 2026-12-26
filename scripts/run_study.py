"""Paired Lite studies. Plan without model calls, run, evaluate and summarize separately."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import math
import subprocess
import sys
from dataclasses import dataclass, asdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import yaml
from mirca.critical_agent.skill_policy import (
    DEFAULT_K,
    MAIN_CUTOFF,
    SENSITIVITY_CUTOFFS,
    K_GRID,
    STEP_GRID,
)
from scripts.study_protocol import bind, ids, sha, pin_suite


@dataclass(frozen=True)
class Arm:
    name: str
    evidence: str = "full"
    skill_k: int = DEFAULT_K
    cutoff: float = MAIN_CUTOFF
    steps: int = 500
    pair: str = ""


def matrix(family):
    ablation = [Arm(name, name) for name in ("llm-only", "mi-only", "skills-only", "full")]
    cutoff = [Arm(f"cutoff-{cut:.2f}", cutoff=cut) for cut in SENSITIVITY_CUTOFFS]
    sensitivity = [
        Arm("full"),
        *cutoff,
        *(Arm(f"k-{k}", skill_k=k) for k in K_GRID if k != DEFAULT_K),
        *(Arm(f"steps-{s}", steps=s) for s in STEP_GRID if s != 500),
    ]
    timing = []
    for a in ablation + cutoff:
        for ctrl in (True, False):
            timing.append(
                Arm(
                    "timing-" + a.name + ("-ctrl" if ctrl else "-fb"),
                    "monitor" if ctrl else a.evidence,
                    a.skill_k,
                    a.cutoff,
                    500,
                    a.name,
                )
            )
    groups = dict(ablation=ablation, sensitivity=sensitivity, timing=timing)
    return list(dict.fromkeys(a for key, g in groups.items() if family in ("all", key) for a in g))


def options(parser):
    for key in (
        "config",
        "tasks",
        "trajectories",
        "select",
        "train-ids",
        "all-test-ids",
        "skills-dir",
        "memory-dir",
        "mi-calibration",
        "output-dir",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--stage", choices=("plan", "run", "eval", "report"), default="plan")
    parser.add_argument("--workers", type=int, default=2)


def command(a, locator, localizations, arm, directory, packet=None):
    params = dict(
        config=a.config,
        tasks=a.tasks,
        trajectories=a.trajectories,
        select=a.select,
        train_ids=a.train_ids,
        all_test_ids=a.all_test_ids,
        skills_dir=a.skills_dir,
        memory_dir=a.memory_dir,
        mi_calibration=a.mi_calibration,
        output_dir=directory,
        localizations=localizations,
        steps=arm.steps,
        evidence=arm.evidence,
        cutoff=f"{arm.cutoff:.2f}",
        skill_k=arm.skill_k,
    )
    if packet:
        params["source_ablation"] = packet
    return [
        sys.executable,
        str(HERE / "run_swe.py"),
        {"AgentTracer": "AgenTracer", "LLMJudge": "LLM-as-Judge"}.get(locator, locator) + "+MRR",
        "--dataset",
        "lite",
        *(arg for k, v in params.items() for arg in ("--" + k.replace("_", "-"), str(v))),
    ]


def ledger(directory, selection):
    rows = {}
    path = directory / "results.jsonl"
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["task_id"]
        if key not in selection or key in rows:
            raise ValueError("foreign or duplicate record " + key)
        if (
            row.get("error")
            or row.get("final_failure_reason") == "infrastructure"
            or not row.get("rounds")
        ):
            continue
        if not row.get("localization_immutable_digest") or not row.get(
            "redo_evidence_audit", {}
        ).get("mi_probe_ran"):
            raise ValueError("missing frozen locator or probe audit")
        rows[key] = row
    return rows


def evaluate(a, directory):
    selection = ids(a.select)
    rows = ledger(directory, selection)
    if set(rows) != selection:
        raise RuntimeError(f"uncompleted cases in {directory}: {sorted(selection - rows.keys())}")
    pred = directory / "predictions.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "export_latest_rewind_predictions.py"),
            "--results",
            str(directory / "results.jsonl"),
            "--task-ids",
            str(a.select),
            "--output",
            str(pred),
            "--manifest",
            str(directory / "prediction_audit.json"),
            "--model-name",
            "mirca",
            "--project-root",
            str(Path.cwd()),
        ],
        check=True,
    )
    run_id = (
        "mirca-" + hashlib.sha256((str(directory.resolve()) + sha(pred)).encode()).hexdigest()[:20]
    )
    bind(
        directory / "evaluation.json",
        dict(run_id=run_id, sha256=sha(pred), results=sha(directory / "results.jsonl")),
    )
    if any(json.loads(line)["model_patch"].strip() for line in pred.read_text().splitlines()):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "swebench.harness.run_evaluation",
                "--dataset_name",
                "princeton-nlp/SWE-bench_Lite",
                "--predictions_path",
                str(pred.resolve()),
                "--max_workers",
                str(a.workers),
                "--run_id",
                run_id,
            ],
            cwd=directory,
            check=True,
        )


def read_outcomes(directory, selection):
    evaluation = directory / "evaluation.json"
    if not evaluation.exists():
        return {}, []
    ev = json.loads(evaluation.read_text())
    pred = directory / "predictions.jsonl"
    if sha(pred) != ev["sha256"] or sha(directory / "results.jsonl") != ev["results"]:
        raise ValueError("evaluation input has changed")
    official = {}
    empty = []
    for line in pred.read_text().splitlines():
        p = json.loads(line)
        task = p["instance_id"]
        if task not in selection or task in official or task in empty:
            raise ValueError("unexpected prediction")
        if not p["model_patch"].strip():
            empty.append(task)
            continue
        path = directory / "logs/run_evaluation" / ev["run_id"] / "mirca" / task / "report.json"
        if path.exists():
            result = json.loads(path.read_text())[task]
            if type(result.get("resolved")) is bool:
                official[task] = result["resolved"]
    return official, empty


def case_tests(directory, task):
    """Only summarize test outcomes actually reported by the harness."""
    ev = directory / "evaluation.json"
    if not ev.exists():
        return {}
    run_id = json.loads(ev.read_text())["run_id"]
    path = directory / "logs/run_evaluation" / run_id / "mirca" / task / "report.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())[task].get("tests_status") or {}
    counts = {}
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        group = data.get(key, {})
        ok, failed = group.get("success"), group.get("failure")
        if isinstance(ok, list) and isinstance(failed, list):
            n = len(ok) + len(failed)
            counts[key] = dict(passed=len(ok), total=n, rate=len(ok) / n if n else None)
    return counts


def validate_delivery(r, arm):
    audit = r["redo_evidence_audit"]
    skills = audit["skill_ids"]
    scores = audit["skill_similarity"]
    if (
        audit.get("arm") != arm.evidence
        or audit.get("skill_min_similarity") != arm.cutoff
        or not audit.get("skill_retrieval_ran")
        or not audit.get("entity_type_check_passed")
        or not audit.get("mi_doc_ids")
        or not audit.get("mi_raw_values")
        or len(scores) != len(skills)
        or len(scores) > arm.skill_k
        or len(set(skills)) != len(skills)
        or any(not arm.cutoff <= score <= 1.000001 for score in scores)
        or bool(audit.get("no_skill_match")) != (not skills)
    ):
        raise ValueError("arm, cutoff, or recorded MI/skill evidence mismatch")
    return list(zip(skills, scores))


def paired(times, ctrl):
    keys = sorted(times.keys() & ctrl.keys())
    if not keys:
        return dict(n=0)
    diff = [times[k] - ctrl[k] for k in keys]
    return dict(
        n=len(diff),
        ctrl_s=statistics.mean(ctrl[k] for k in keys),
        feedback_s=statistics.mean(times[k] for k in keys),
        mean_delta_s=statistics.mean(diff),
        median_delta_s=statistics.median(diff),
    )


def category(diagnosis):
    """Assign categories using only the monitor's frozen pre-replay text."""
    rules = {
        "logic": r"logic|semantic|behavior|condition|algorithm|contract|incorrect (?:value|result)|boundary",
        "tool_edit": r"\btool|edit|shell|command|str_replace|file_editor|wrong file|wrong path",
        "syntax_dependency": r"syntax|indent|dependency|dependencies|import|module|package|environment",
    }
    hits = [k for k, pattern in rules.items() if re.search(pattern, diagnosis, re.I)]
    if len(hits) == 1 and not re.search(
        r"verif|validat|untested|did not test|ambiguous", diagnosis, re.I
    ):
        return hits[0]
    return "compound_verification"


def category_delta(labels, solved, base, total):
    result = {}
    for group in sorted(set(labels.values())):
        selected = {k for k, v in labels.items() if v == group}
        gains = len(selected & (solved - base))
        lost = len(selected & (base - solved))
        result[group] = dict(
            n=len(selected), gained=gains, lost=lost, net_pp=100 * (gains - lost) / total
        )
    return result


def wilson(x, n):
    z = 1.95996398454
    mid = (x + z * z / 2) / (n + z * z)
    dx = z * math.sqrt(x * (n - x) / n + z * z / 4) / (n + z * z)
    return [max(0, mid - dx), min(1, mid + dx)]


def report(a, monitors, arms, *, single_case=False):
    selection = ids(a.select)
    test = ids(a.all_test_ids)
    if not selection <= test:
        raise ValueError("failure cohort outside test")
    # The Appendix D trace is one selected failure. Other tasks cannot be
    # counted as baseline successes merely because they are absent here.
    if single_case:
        if len(selection) != 1:
            raise ValueError("the case study only scores one prediction per arm")
        test = selection
    out = {}
    for locator in monitors:
        timings = {}
        locs = {}
        wins = {}
        labels = {}
        case_pair = None
        out[locator] = {}
        for arm in arms:
            directory = a.output_dir / locator / arm.name
            rows = ledger(directory, selection)
            for key, r in rows.items():
                matched = validate_delivery(r, arm)
                if single_case:
                    packet = r["redo_evidence_audit"]["source_ablation"]
                    if packet["arm"] != arm.name or packet["cutoff"] != MAIN_CUTOFF:
                        raise ValueError("wrong case-study arm")
                    shared = {k: v for k, v in packet.items() if k != "arm"}
                    if case_pair is not None and shared != case_pair:
                        raise ValueError("case arms disagree on evidence")
                    if matched != [(s["id"], s["similarity"]) for s in packet["matched_skills"]]:
                        raise ValueError("case skills disagree with recorded matches")
                    case_pair = shared
                diagnosis = r.get("localization_result") or {}
                labels[key] = category(diagnosis.get("error_reason") or r.get("locate_reason", ""))
                frozen = (
                    r["trajectory_id"],
                    r["localization_immutable_digest"],
                    r["redo_evidence_audit"].get("training_example"),
                )
                if locs.setdefault(key, frozen) != frozen:
                    raise ValueError(f"unpaired localization, input, or example for {key}")
            official, empty = read_outcomes(directory, selection)
            solved = {k for k, v in official.items() if v}
            missing = sorted(selection - set(official) - set(empty))
            full_count = len(test) - len(selection) + len(solved)
            record = dict(
                n=len(selection),
                executed=len(rows),
                official=len(official),
                empty=empty,
                pending=missing,
                recovered=len(solved),
                test_n=len(test),
                recovery_lower_bound=len(solved) / len(selection),
                resolved_lower_bound=full_count / len(test),
                resolved=full_count if not missing else None,
                success_ids=sorted(solved),
            )
            if single_case:
                task = next(iter(selection))
                record.update(
                    scope="case_only",
                    case_id=task,
                    tests=case_tests(directory, task),
                    matches=case_pair["matched_skills"] if rows else None,
                    official_resolved=official.get(task),
                )
            if not missing:
                wins[arm.name] = solved
                if not single_case:
                    record.update(
                        recovery_wilson95=wilson(len(solved), len(selection)),
                        resolved_wilson95=wilson(full_count, len(test)),
                    )
            if arm.pair:
                times = {k: r["elapsed_total_s"] for k, r in rows.items()}
                if arm.evidence == "monitor":
                    timings[arm.pair] = times
                else:
                    record["paired_time"] = paired(times, timings[arm.pair])
                    ctrl_name = "timing-" + arm.pair + "-ctrl"
                    if ctrl_name in wins and not missing:
                        record["category_delta"] = category_delta(
                            labels, solved, wins[ctrl_name], len(test)
                        )
            out[locator][arm.name] = record
        for left, right in [
            ("full", "mi-only"),
            ("full", "skills-only"),
            ("skills-only", "llm-only"),
            ("mi-only", "llm-only"),
        ]:
            if left in wins and right in wins:
                out[locator][left + " vs " + right] = dict(
                    gained=sorted(wins[left] - wins[right]), lost=sorted(wins[right] - wins[left])
                )
        if {"full", "mi-only", "skills-only", "llm-only"} <= wins.keys():
            out[locator]["interaction_pp"] = (
                100
                * (
                    len(wins["full"])
                    - len(wins["mi-only"])
                    - len(wins["skills-only"])
                    + len(wins["llm-only"])
                )
                / len(test)
            )
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--at", type=Path, required=True)
    p.add_argument("--judge", type=Path, required=True)
    p.add_argument("--family", choices=("ablation", "sensitivity", "timing", "all"), default="all")
    a = p.parse_args()
    model = yaml.safe_load(a.config.read_text())["llm"]["act_agent"]["model"].split("/")[-1]
    if (
        model.lower() != "gpt-oss-20b"
        or len(ids(a.all_test_ids)) != 150
        or len(ids(a.train_ids)) != 150
    ):
        p.error("requires GPT-OSS-20B Lite train150/test150 and the complete baseline failure subset")
    if ids(a.train_ids) & ids(a.all_test_ids) or not ids(a.select) <= ids(a.all_test_ids):
        p.error("split mismatch")
    monitors = {"AgenTracer": a.at, "LLM-as-Judge": a.judge}
    arms = matrix(a.family)
    if a.stage != "plan":
        pin_suite(a, monitors)
    if a.stage == "report":
        report(a, monitors, arms)
        return
    for name, loc in monitors.items():
        for arm in arms:
            directory = a.output_dir / name / arm.name
            cmd = command(a, name, loc, arm, directory)
            if a.stage == "plan":
                print(json.dumps({"arm": asdict(arm), "argv": cmd}))
            elif a.stage == "eval":
                evaluate(a, directory)
            else:
                if (directory / "evaluation.json").is_file() or set(
                    ledger(directory, ids(a.select))
                ) == ids(a.select):
                    continue
                subprocess.run(cmd, check=True)
                if set(ledger(directory, ids(a.select))) != ids(a.select):
                    raise RuntimeError("incomplete run: " + str(directory))


if __name__ == "__main__":
    main()
