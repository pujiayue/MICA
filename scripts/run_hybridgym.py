"""HybridGym-Issue training, evaluation and paired recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import os

from hybridgym_runtime import MODELS, ROOT, PROFILE, load_dataset, run_act, save, verdict, finalize
from hybridgym_protocol import (
    ARMS,
    L1,
    HYBRID_CUTOFF,
    stages,
    prepare_inputs,
    bind_run,
    read_prefix,
    prefix_path,
    build_self,
)
from hybridgym_methods import process_method, recover, freeze_skills, verify_frozen, induce_taxonomy

METHODS = {
    "Base": "baseline",
    "AgenTracer": "agenttracer",
    "LLM-as-Judge": "llm_judge",
    "AgenTracer+MRR": "l1_agenttracer",
    "LLM-as-Judge+MRR": "l1_llm_judge",
    "VEP-Shared": "l3_shared",
    "VEP-Self": "l3_self",
    "AdaMAST": "adamast",
    "AdaMAST+MRR": "l1_adamast",
    "Train": "skills_training",
}
NAMES = {v: k for k, v in METHODS.items()}


def endpoint(key):
    fallback = "http://127.0.0.1:" + ("19751" if key == "qwen36_35b_a3b" else "19750") + "/v1"
    url = os.environ.get(
        "MIRCA_HYBRID_URL_" + key.upper(), os.environ.get("MIRCA_LLM_BASE_URL", fallback)
    )
    if "@" in url or "?" in url:
        raise ValueError("keep service credentials out of the URL")
    return url


def plan(key, selected):
    sequence = stages(key, selected)
    if (
        "l3_self" in sequence
        and not prefix_path(key, "l3_self").exists()
        and "skills_training" not in sequence
    ):
        sequence = stages(key, ["skills_training"]) + [
            s for s in sequence if s not in stages(key, ["skills_training"])
        ]
    return dict(
        model=MODELS[key],
        profile=PROFILE,
        methods=[NAMES[a] for a in selected],
        stages=sequence,
        diagnostic_skill_k=3,
        cutoff=HYBRID_CUTOFF,
        locator_tokens=1024,
        rewind_limit=3,
    )


def checked(path, case, key, stage):
    row = json.loads(path.read_text())
    if (
        row.get("instance_id") != case
        or row.get("model") != MODELS[key]
        or row.get("arm") != stage
        or row.get("error")
        or row.get("metadata", {}).get("error")
        or row.get("verdict") not in ("empty", "correct", "wrong_localization", "wrong_comments")
    ):
        raise ValueError(f"invalid completion for {stage}/{case}")
    if stage in L1 and row.get("source") != "CARRY_BASELINE_CORRECT":
        if not row.get("probe_ran") or not row.get("localization_reused"):
            raise ValueError("missing paired diagnosis or measured evidence")
    return row


def execute(key, stage, task, train, test, prefix=""):
    case = task["instance_id"]
    split = train if stage not in ARMS else test
    if case not in split or case in set(train) & set(test):
        raise ValueError("incorrect stage split")
    folder = ROOT / "runs" / key / stage
    dest = folder / "completed" / (case + ".json")
    job = folder / "jobs" / case
    job.mkdir(parents=True, exist_ok=True)
    with (job / "case.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            checked(dest, case, key, stage)
            return
        url = endpoint(key)
        if stage in ("baseline", "train_initial", "l3_shared", "l3_self"):
            if bool(prefix) != (stage in ("l3_shared", "l3_self")):
                raise ValueError("prefix misrouted")
            attempt = len(list(job.glob("attempt-*"))) + 1
            row = run_act(task, key, url, job / f"attempt-{attempt}", prefix=prefix)
            if prefix and row.get("prefix_sha256") != hashlib.sha256(prefix.encode()).hexdigest():
                raise RuntimeError("unverified VEP prefix")
        elif stage in ("agenttracer", "llm_judge", "l1_agenttracer", "l1_llm_judge"):
            baseline = checked(
                ROOT / "runs" / key / "baseline" / "completed" / (case + ".json"),
                case,
                key,
                "baseline",
            )
            if baseline["verdict"] != verdict(task, baseline["test_result"]["git_patch"]):
                raise ValueError("stale baseline verdict")
            row = recover(task, key, stage, url, job, baseline, train, test)
        else:
            row = process_method(task, key, stage, url, job, train, test)
        if row.get("error") or row.get("metadata", {}).get("error"):
            raise RuntimeError(f"infrastructure failure in {stage}/{case}")
        if row["instance_id"] != case or row["metadata"]["model"] != MODELS[key]:
            raise ValueError("wrong output identity")
        row.update(
            arm=stage, model=MODELS[key], verdict=verdict(task, row["test_result"]["git_patch"])
        )
        save(dest, row)


def evaluate(folder, stage, key, ids, data):
    output = folder / "output.jsonl"
    tmp = folder / "output.tmp"
    with tmp.open("w") as stream:
        for case in ids:
            row = checked(folder / "completed" / (case + ".json"), case, key, stage)
            if verdict(data[case], row["test_result"]["git_patch"]) != row["verdict"]:
                raise ValueError("stored verdict differs from official evaluator")
            # Only the private scoring file needs the reference patch.
            item = dict(
                instance_id=case,
                instance={"patch": data[case]["patch"]},
                test_result=row["test_result"],
            )
            stream.write(json.dumps(item) + "\n")
    tmp.replace(output)
    result = finalize(output, ids, folder)
    if result["denominator"] != len(ids) or result["missing"]:
        raise RuntimeError("incomplete stage")
    return result


def run(key, selected, mode, workers):
    data, train, test = load_dataset()
    root = ROOT / "runs" / key
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_run(key)
        sequence = plan(key, selected)["stages"] if mode == "run" else selected
        for stage in sequence:
            folder = root / stage
            ids = test if stage in ARMS else train
            prefix = ""
            if mode == "run":
                if stage == "adamast":
                    induce_taxonomy(key, data, train, test, endpoint(key))
                if stage in L1:
                    verify_frozen(key, train, test)
                if stage == "l3_self" and not prefix_path(key, stage).exists():
                    build_self(key, train, test)
                if stage in ("l3_shared", "l3_self"):
                    prefix, digest = read_prefix(key, stage, train, test)
                    stamp = folder / "prefix_binding.json"
                    if stamp.exists() and json.loads(stamp.read_text()) != {"sha256": digest}:
                        raise ValueError("prefix changed on resume")
                    save(stamp, {"sha256": digest})
                missing = [i for i in ids if not (folder / "completed" / (i + ".json")).exists()]
                print(
                    key, NAMES.get(stage, stage), len(ids) - len(missing), "/", len(ids), flush=True
                )
                if workers == 1 or stage == "skills_training":
                    for case in missing:
                        execute(key, stage, data[case], train, test, prefix)
                elif missing:
                    with ProcessPoolExecutor(
                        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
                    ) as pool:
                        jobs = [
                            pool.submit(execute, key, stage, data[c], train, test, prefix)
                            for c in missing
                        ]
                        try:
                            for future in as_completed(jobs):
                                future.result()
                        except BaseException:
                            for job in jobs:
                                job.cancel()
                            raise
            summary = evaluate(folder, stage, key, ids, data)
            if stage == "skills_training" and mode == "run":
                freeze_skills(key, data, train, test)
            if stage in L1 and mode == "run":
                verify_frozen(key, train, test)
            if stage in selected:
                results[NAMES[stage]] = {
                    k: summary[k]
                    for k in (
                        "correct",
                        "denominator",
                        "empty",
                        "wrong_comments",
                        "wrong_localization",
                    )
                }
    return results


def main():
    if not __debug__:
        raise RuntimeError("protocol integrity checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "plan", "run", "eval"), default="run")
    parser.add_argument("--model", choices=[*MODELS, "all"])
    parser.add_argument(
        "--method",
        "--arm",
        nargs="+",
        choices=[*METHODS, "all"],
        default=["AdaMAST", "AdaMAST+MRR"],
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare_inputs()
        load_dataset()
        print("Validated the offline split and evaluator.")
        return
    if not args.model or args.workers < 1:
        parser.error("select --model and a positive --workers value")
    selected = (
        list(ARMS) if "all" in args.method else list(dict.fromkeys(METHODS[x] for x in args.method))
    )
    models = list(MODELS) if args.model == "all" else [args.model]
    if args.stage == "plan":
        print(json.dumps([plan(key, selected) for key in models], indent=2))
        return
    for key in models:
        print(json.dumps({MODELS[key]: run(key, selected, args.stage, args.workers)}, indent=2))


if __name__ == "__main__":
    main()
