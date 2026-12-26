"""Bind the evidence, split and arm to a single run. No outcomes are input to the model."""

import hashlib
import json
from pathlib import Path
import yaml
from mirca.critical_agent.skill_policy import CASE_CUTOFF


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids(path):
    if not path:
        raise ValueError("both --train-ids and --all-test-ids are required")
    text = Path(path).read_text().strip()
    rows = json.loads(text) if text.startswith("[") else text.split()
    if (
        not rows
        or any(not isinstance(t, str) or not t.strip() for t in rows)
        or len(rows) != len(set(rows))
    ):
        raise ValueError("invalid or repeated task IDs")
    return set(rows)


def check_reference(path, train):
    cfg = yaml.safe_load(Path(path).read_text())
    probes = cfg.get("probes") or {}
    if probes.get("train_layer_norms"):
        source = probes.get("train_reference_ids")
        if not isinstance(source, list) or not source or not set(source) <= train:
            raise ValueError("layer norms require verified training reference IDs")
    return cfg["llm"]


def sources(args):
    train, test = ids(args.train_ids), ids(args.all_test_ids)
    if train & test or not ids(args.select) <= test:
        raise ValueError("overlapping train/test or unexpected evaluation IDs")
    cfg = check_reference(args.config, train)
    proxy = args.method == "L1-AgentTracer" and cfg.get("agentracer", {}).get("mode") == "proxy"
    seen = set()
    files = {}
    warnings = []
    for f in sorted(args.memory_dir.glob("*.json")):
        entry = json.loads(f.read_text())
        key = entry["task_id"]
        provenance = entry.get("provenance") or {}
        if (
            key not in train
            or provenance.get("split_role") != "train"
            or provenance.get("task_id", key) != key
            or entry.get("success") is not True
        ):
            raise ValueError("unverified or held-out training memory: " + f.name)
        seen.add(key)
        files["memory/" + f.name] = sha(f)
    for f in sorted(args.skills_dir.glob("*/skill.json")):
        skill = json.loads(f.read_text())
        support = {r["task_id"] for r in skill.get("source_cases", [])}
        if not support <= train:
            raise ValueError("held-out or unverified skill source")
        if len(support) < 2 and skill["skill_id"] != "skill_feedback_summary":
            if not proxy:
                raise ValueError("diagnostic skill lacks two independent sources")
            warnings.append("single-source legacy skill: proxy smoke only")
        if (
            skill["skill_id"] == "skill_feedback_summary"
            and not support
            and len(skill.get("history", [])) > 1
        ):
            if not proxy:
                raise ValueError("feedback summary missing train provenance")
            warnings.append("legacy feedback summary: proxy smoke only")
        files["skills/" + f.parent.name] = sha(f)
    if not seen or not any(k.startswith("skills/") for k in files):
        raise ValueError("both frozen training memory and skills required")
    return {"files": files, "proxy_smoke_only": proxy, "warnings": warnings}


def bind(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("run inputs changed. Use a new output directory")
        return
    with path.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)


def trajectories_digest(root):
    files = {f.name: sha(f) for f in sorted(root.glob("*.jsonl"))}
    if not files:
        raise ValueError("empty failure trajectory collection")
    return files


def pin_suite(args, monitors):
    """Compare even adjacent runs to the same frozen data, not just the same paths."""
    from types import SimpleNamespace

    record = {
        key: sha(getattr(args, key))
        for key in ("config", "select", "tasks", "train_ids", "all_test_ids", "mi_calibration")
    }
    for name in ("case_spec", "excerpt"):
        if getattr(args, name, None):
            record[name] = sha(getattr(args, name))
    record["localizations"] = {key: sha(file) for key, file in monitors.items()}
    record["trajectories"] = trajectories_digest(args.trajectories)
    storage = {"AgenTracer": "AgentTracer", "LLM-as-Judge": "LLMJudge"}
    record["libraries"] = {
        key: sources(SimpleNamespace(**vars(args), method="L1-" + storage.get(key, key))) for key in monitors
    }
    path = args.output_dir / "study_inputs.json"
    if args.stage != "run" and not path.exists():
        raise ValueError("missing frozen input manifest")
    bind(path, record)


def validate_inputs(args):
    record = sources(args)
    record["trajectories"] = trajectories_digest(args.trajectories)
    if args.source_ablation:
        if (args.method, args.dataset, args.skill_k, args.cutoff, args.steps, args.evidence) != (
            "L1-AgentTracer",
            "lite",
            3,
            CASE_CUTOFF,
            500,
            "full",
        ):
            raise ValueError("Appendix D requires its fixed task settings")
    record.update(
        {
            key: getattr(args, key)
            for key in ("method", "dataset", "skill_k", "cutoff", "steps", "evidence")
        }
    )
    for key in (
        "config",
        "select",
        "tasks",
        "localizations",
        "train_ids",
        "all_test_ids",
        "mi_calibration",
        "source_ablation",
    ):
        path = getattr(args, key, None)
        if path:
            record[key] = sha(path)
    if (
        args.output_dir.exists()
        and any(args.output_dir.iterdir())
        and not (args.output_dir / "protocol.json").exists()
    ):
        raise ValueError("cannot resume an untracked run")
    bind(args.output_dir / "protocol.json", record)
