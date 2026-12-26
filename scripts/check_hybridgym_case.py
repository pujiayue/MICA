"""Exercise all nine test arms on one held-out issue with frozen training artifacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import re
from pathlib import Path

from hybridgym_methods import real_probes, taxonomy_path, verify_frozen
from hybridgym_protocol import ARMS, L1, PROTOCOL, HYBRID_CUTOFF, prefix_path, read_prefix
from hybridgym_runtime import DATA, MODELS, PROFILE, ROOT, load_dataset, save, sha
from run_hybridgym import execute, checked, evaluate, NAMES

# An augmented method needs the completed pure method, including its frozen diagnosis.
WAVES = (
    ("baseline", "adamast", "l3_shared", "l3_self"),
    ("agenttracer", "llm_judge", "l1_adamast"),
    ("l1_agenttracer", "l1_llm_judge"),
)


def bind_inputs(key, case, train, test, root, *, evaluate_only=False):
    if case not in test or case in train:
        raise ValueError("select one held-out test ID")
    if (root / "protocol.json").exists():
        raise ValueError("use a separate private root for the single-case check")
    verify_frozen(key, train, test)
    taxonomy = taxonomy_path(key)
    payload = json.loads(taxonomy.read_text())
    sources = payload["source_task_ids"]
    if (
        payload["model"] != MODELS[key]
        or payload["status"] != "frozen"
        or not sources
        or not set(sources) <= set(train)
        or set(sources) & set(test)
        or len(sources) != len(set(sources))
        or not payload.get("codes")
        or payload["forbidden_test_ids_sha256"] != sha(DATA / "test.txt")
    ):
        raise ValueError("mismatched training taxonomy")
    prefixes = {arm: read_prefix(key, arm, train, test) for arm in ("l3_shared", "l3_self")}
    signature = dict(
        protocol=PROTOCOL,
        model=MODELS[key],
        case=case,
        profile=PROFILE,
        cutoff=HYBRID_CUTOFF,
        skills=sha(root / "skills_frozen" / "frozen_manifest.json"),
        taxonomy=sha(taxonomy),
        prefixes={a: p[1] for a, p in prefixes.items()},
        inputs={
            name: sha(DATA / name)
            for name in (
                "train.txt",
                "test.txt",
                "hybridgym_issue_localize_1500.jsonl",
                "instruction_template.txt",
                "eval_localize.py",
            )
        },
    )
    stamp = root / "single_case.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != signature:
            raise ValueError("single-case inputs changed, use a fresh private root")
    elif evaluate_only or any((root / a).exists() for a in ARMS):
        raise ValueError("cannot reuse unbound test results")
    else:
        save(stamp, signature)
    return {a: p[0] for a, p in prefixes.items()}


def verify_dispatch(folder, case, row, prefix=""):
    """Verify the SDK actually received the recorded input and produced responses."""
    trace = Path(row["trajectory"])
    if not trace.resolve().is_relative_to((folder / "jobs" / case).resolve()):
        raise ValueError("foreign execution trace")
    audit = json.loads((trace.parent / "act_input_audit.json").read_text())
    if audit["profile"] != PROFILE or audit["model"] != row["metadata"]["model"]:
        raise ValueError("different Act settings")
    system = []
    prompt = None
    replies = set()
    with (trace.parent / "events.jsonl").open() as events:
        for line in events:
            event = json.loads(line)
            if event["kind"] == "SystemPromptEvent":
                system.append(event["system_prompt"]["text"])
            if event["kind"] == "MessageEvent" and event["source"] == "user" and prompt is None:
                prompt = "".join(x.get("text", "") for x in event["llm_message"]["content"])
            if (
                event["kind"] in {"ActionEvent", "MessageEvent"}
                and event["source"] == "agent"
                and event.get("llm_response_id")
            ):
                replies.add(event["llm_response_id"])
    if not prompt or hashlib.sha256(prompt.encode()).hexdigest() != audit["prompt_sha256"]:
        raise ValueError("SDK prompt mismatch")
    if prefix and (
        len(system) != 1
        or not system[0].startswith(prefix + "\n\n")
        or system[0].count(prefix) != 1
    ):
        raise ValueError("missing or repeated VEP prefix")
    n = row["metadata"]["iterations"]
    if (
        not replies
        or len(replies) != row["metadata"]["actual_response_events"]
        or not len(replies) <= n <= PROFILE["max_iterations"]
    ):
        raise ValueError("missing or unbounded Act responses")
    return n


def count_calls(folder, case, row, prefix=""):
    if row.get("source") == "CARRY_BASELINE_CORRECT":
        return 0
    if folder.name == "baseline" or prefix:
        return verify_dispatch(folder, case, row, prefix)
    job = folder / "jobs" / case
    rounds = row["bounded_rounds"]
    if not 1 <= len(rounds) <= 3 or row["trajectory"] != rounds[-1]["trajectory"]:
        raise ValueError("invalid recovery sequence")
    count = 0
    for i, entry in enumerate(rounds, 1):
        completed = json.loads((job / f"round{i}" / "completed.json").read_text())
        if (
            entry["round"] != i
            or entry["trajectory"] != completed["trajectory"]
            or completed.get("error")
        ):
            raise ValueError("mismatched round trace")
        count += verify_dispatch(folder, case, completed)
    return count


def verify_redo(folder, case, row):
    """Check the recorded feedback and the exact prompt dispatched in each MRR round."""
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder

    job = folder / "jobs" / case
    rounds = row["bounded_rounds"]
    if not 1 <= len(rounds) <= 3:
        raise ValueError("missing or unbounded redo")
    probes = set()
    for number, entry in enumerate(rounds, 1):
        record = json.loads((job / f"mi_skills_round{number}.json").read_text())
        evidence = record["evidence"]
        if (
            entry["round"] != number
            or record["localization_digest"] != row["localization_immutable_digest"]
            or record["probe_ran"] is not True
            or evidence["mi_probe_ran"] is not True
            or not evidence["mi_doc_ids"]
            or not real_probes(evidence["mi_raw_values"])
            or not evidence["skill_retrieval_ran"]
            or evidence["skill_min_similarity"] != HYBRID_CUTOFF
            or bool(evidence["skill_ids"]) == bool(evidence["no_skill_match"])
        ):
            raise ValueError("incomplete evidence for the paired MRR round")
        probes.update(evidence["mi_raw_values"])
        completed = json.loads((job / f"round{number}" / "completed.json").read_text())
        trace = job / f"round{number}" / Path(entry["trajectory"]).parent.name / "trajectory.jsonl"
        if (
            completed["trajectory"] != entry["trajectory"]
            or trace.resolve() != Path(entry["trajectory"]).resolve()
            or completed["metadata"]["actual_response_events"] < 1
            or completed.get("error")
        ):
            raise ValueError("missing Act response for MRR")
        meta, steps = TrajectoryRecorder.load(trace)
        audit = json.loads((trace.parent / "act_input_audit.json").read_text())
        prompt = meta.task_description
        if (
            not steps
            or meta.task_id != case
            or not record["redo_feedback"].strip()
            or hashlib.sha256(prompt.encode()).hexdigest() != audit["prompt_sha256"]
            or not prompt.endswith("\nPlease redo the localization task and leave your comments.")
        ):
            raise ValueError("unverified Act input")
        if (
            audit.get("redo_feedback_sha256")
            != hashlib.sha256(record["redo_feedback"].encode()).hexdigest()
        ):
            raise ValueError("redo feedback differs from the recorded Act input")
        # Act rewrites references to previous checkouts for the fresh workspace.
        expected = record["redo_feedback"]
        if audit.get("workspace"):
            expected = re.sub(
                re.escape(str(ROOT / "workspaces")) + r"/[A-Za-z0-9_.-]+",
                lambda _: audit["workspace"],
                expected,
            )
        if not prompt.endswith(
            expected + "\nPlease redo the localization task and leave your comments."
        ):
            raise ValueError("recorded correction missing from delivered prompt")
    return sorted(probes)


def check_case(key, case, workers=1, *, evaluate_only=False):
    data, train, test = load_dataset()
    root = ROOT / "runs" / key
    root.mkdir(exist_ok=True, parents=True)
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefixes = bind_inputs(key, case, train, test, root, evaluate_only=evaluate_only)
        if not evaluate_only:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                for wave in WAVES:
                    jobs = {
                        pool.submit(
                            execute, key, arm, data[case], train, test, prefixes.get(arm, "")
                        ): arm
                        for arm in wave
                    }
                    for f in as_completed(jobs):
                        f.result()
                        print("completed", NAMES[jobs[f]], flush=True)
        bind_inputs(key, case, train, test, root, evaluate_only=True)
        result = {}
        for arm in ARMS:
            folder = root / arm
            row = checked(folder / "completed" / (case + ".json"), case, key, arm)
            if arm in prefixes and row.get("prefix_sha256") != sha(
                prefix_path(key, arm) / "prefix.txt"
            ):
                raise ValueError("wrong VEP prefix")
            carried = row.get("source") == "CARRY_BASELINE_CORRECT"
            calls = count_calls(folder, case, row, prefixes.get(arm, ""))
            if arm == "adamast":
                initial = folder / "jobs" / case / "initial_execution" / "completed.json"
                calls += verify_dispatch(folder, case, json.loads(initial.read_text()))
            probes = []
            if arm in L1 and not carried:
                pure = checked(root / arm[3:] / "completed" / (case + ".json"), case, key, arm[3:])
                if (
                    row["localization_result"] != pure["localization_result"]
                    or row["localization_immutable_digest"] != pure["localization_immutable_digest"]
                ):
                    raise ValueError("mismatched pure and MRR diagnoses")
                probes = verify_redo(folder, case, row)
            summary = evaluate(folder, arm, key, [case], data)
            if summary["correct"] != int(row["verdict"] == "correct"):
                raise ValueError("inconsistent official result")
            result[NAMES[arm]] = dict(
                verdict=row["verdict"],
                carried=carried,
                act_calls=calls,
                measured_redo=bool(probes),
                probes=probes,
                rounds=len(row.get("bounded_rounds", [])),
            )
        save(root / "single_case_report.json", result)
        return result


def main():
    if not __debug__:
        raise RuntimeError("enable protocol assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--test-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--eval-only", action="store_true")
    a = parser.parse_args()
    print(
        json.dumps(check_case(a.model, a.test_id, a.workers, evaluate_only=a.eval_only), indent=2)
    )


if __name__ == "__main__":
    main()
