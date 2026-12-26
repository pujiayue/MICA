"""Single-process HybridGym IssueLocalization campaign with persisted stage boundaries."""

import argparse
import fcntl
import json
from hybridgym_runtime import MODELS, ROOT, load_dataset, run_act, save, verdict, finalize
from hybridgym_methods import process_method, freeze_skills, induce_taxonomy


def main():
    if not __debug__:
        raise RuntimeError("protocol integrity checks require Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    args = p.parse_args()
    key = args.model
    data, train, test = load_dataset()
    url = "http://127.0.0.1:" + ("19751" if key == "qwen36_35b_a3b" else "19750") + "/v1"
    root = ROOT / "runs" / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in (
            "train_initial",
            "adamast",
            "train_baseline_repair",
            "skills_training",
            "l1_adamast",
        ):
            if stage == "train_baseline_repair" and key not in ("qwen35_4b", "qwen35_9b"):
                continue
            if stage == "adamast":
                induce_taxonomy(key, data, train, test)
            if stage == "l1_adamast":
                freeze_skills(key, data, train, test)
            ids = test if stage in ("adamast", "l1_adamast") else train
            folder = root / stage
            for case in ids:
                dest = folder / "completed" / (case + ".json")
                if dest.exists():
                    continue
                job = folder / "jobs" / case
                job.mkdir(parents=True, exist_ok=True)
                if stage == "train_initial":
                    row = run_act(data[case], key, url, job / "initial")
                else:
                    row = process_method(data[case], key, stage, url, job, train, test)
                error = row.get("error") or row.get("metadata", {}).get("error")
                if error:
                    raise RuntimeError(error)
                row.update(instance=data[case], arm=stage, model=MODELS[key])
                row["verdict"] = verdict(data[case], row["test_result"]["git_patch"])
                save(dest, row)
            output = folder / "output.jsonl"
            with output.open("w") as stream:
                for case in ids:
                    record = json.loads((folder / "completed" / (case + ".json")).read_text())
                    stream.write(json.dumps(record) + "\n")
            summary = finalize(output, ids, folder)
            if summary["denominator"] != len(ids) or summary["missing"]:
                raise RuntimeError("incomplete stage: " + stage)


if __name__ == "__main__":
    main()
