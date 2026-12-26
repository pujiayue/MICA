"""HybridGym-Issue only. All inputs and outputs live under the operator's private root."""

from collections import defaultdict
import hashlib
import json

from hybridgym_runtime import DATA, MODELS, ROOT, PROFILE, save, sha

# Frozen input to the original split hash.
SPLIT_SEED = "mica-hybridgym-1500-repo-balanced-750-750-20260929"
ARMS = (
    "baseline",
    "agenttracer",
    "llm_judge",
    "l1_agenttracer",
    "l1_llm_judge",
    "l3_shared",
    "l3_self",
    "adamast",
    "l1_adamast",
)
L1 = frozenset(a for a in ARMS if a.startswith("l1_"))
CRITIC_MODELS = ("qwen35_4b", "qwen35_9b")
HYBRID_CUTOFF = 0.28
PROTOCOL = "hybridgym-issue-replay-v1"


def split_cases(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["repo"]].append(row["instance_id"])
    train, test, extras = [], [], []
    for repo, ids in sorted(groups.items()):
        ids.sort(key=lambda x: hashlib.sha256(f"{SPLIT_SEED}|{repo}|{x}".encode()).hexdigest())
        half = len(ids) // 2
        train.extend(ids[:half])
        test.extend(ids[len(ids) - half :])
        if len(ids) % 2:
            extras.append(ids[half])
    for case in extras:
        (train if len(train) <= len(test) else test).append(case)
    return sorted(train), sorted(test)


def prepare_inputs():
    """Bind the local protocol to user-supplied files without replacing any old split."""
    from hybridgym_runtime import read_jsonl, official_module

    path = DATA / "hybridgym_issue_localize_1500.jsonl"
    rows = read_jsonl(path)
    validate_population(rows)
    official_module()
    train, test = split_cases(rows)
    manifest_path = DATA / "SOURCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    hashes = {
        "dataset_sha256": sha(path),
        "instruction_sha256": sha(DATA / "instruction_template.txt"),
    }
    if (
        hashes["instruction_sha256"]
        != "eac2d1ead785e703524808fcc091675b04f52658f0c7de8df520da209203ec64"
    ):
        raise ValueError("HybridGym-Issue instruction template differs from the frozen protocol")
    parts = {}
    for name, ids in (("train", train), ("test", test)):
        file = DATA / f"{name}.txt"
        raw = ("\n".join(ids) + "\n").encode()
        if file.exists() and raw != file.read_bytes():
            raise ValueError(f"private {name} file does not match the frozen balanced split")
        parts[file] = raw
        hashes[name + "_sha256"] = hashlib.sha256(raw).hexdigest()
    for key, value in hashes.items():
        if key in manifest and manifest[key] != value:
            raise ValueError("private input changed: " + key)
    for file, raw in parts.items():
        if not file.exists():
            file.write_bytes(raw)
    if not hashes.items() <= manifest.items():
        save(manifest_path, {**manifest, **hashes})


def validate_population(rows):
    if (
        len(rows) != 1500
        or len({x["instance_id"] for x in rows}) != 1500
        or len({x["repo"] for x in rows}) != 157
        or len({x["base_commit"] for x in rows}) != 1497
    ):
        raise ValueError("expected the fixed HybridGym-Issue offline population")


def stages(key, arms):
    """Include prerequisites once, in execution order."""
    seen = []

    def add(stage):
        if stage in seen:
            return
        if stage in ("agenttracer", "llm_judge"):
            add("baseline")
        if stage == "adamast":
            add("train_initial")
        if stage in L1:
            add(stage[3:])
            add("skills_training")
        if stage == "skills_training":
            add("train_initial")
            if key in CRITIC_MODELS:
                add("train_baseline_repair")
        if stage == "train_baseline_repair":
            add("train_initial")
        seen.append(stage)

    for arm in arms:
        add(arm)
    return seen


def bind_run(key):
    path = ROOT / "runs" / key / "protocol.json"
    if (path.parent / "single_case.json").exists():
        raise ValueError("use a separate private root for a full run")
    signature = dict(
        protocol=PROTOCOL,
        model=MODELS[key],
        profile=PROFILE,
        inputs={
            name: sha(DATA / name)
            for name in (
                "train.txt",
                "test.txt",
                "hybridgym_issue_localize_1500.jsonl",
                "eval_localize.py",
                "instruction_template.txt",
            )
        },
        cutoff=HYBRID_CUTOFF,
        top_k=3,
        monitor_token_limit=1024,
    )
    if path.exists():
        if json.loads(path.read_text()) != signature:
            raise RuntimeError("run inputs or settings changed; use a new private run root")
    elif any(path.parent.glob("*/completed/*.json")):
        raise RuntimeError("cannot silently adopt an unversioned prior run")
    else:
        save(path, signature)


def prefix_path(key, arm):
    if arm not in ("l3_shared", "l3_self"):
        raise ValueError("unknown prefix source")
    return ROOT / "prefixes" / ("shared_verified" if arm == "l3_shared" else key)


def read_prefix(key, arm, train, test):
    from vep_injector import EXPECTED_ALGORITHM, EXPECTED_STAGES, MAX_PREFIX_CHARS

    folder = prefix_path(key, arm)
    obj = json.loads((folder / "manifest.json").read_text())
    path = folder / "prefix.txt"
    if (
        obj["algorithm"] != EXPECTED_ALGORITHM
        or obj["arm"] != arm
        or obj["prefix_sha256"] != sha(path)
        or not obj.get("frozen") is True
    ):
        raise ValueError("unverified prefix")
    sources = obj["source_task_ids"]
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(x, str) and x.strip() for x in sources)
        or len(sources) != len(set(sources))
        or set(sources) & set(test)
    ):
        raise ValueError("invalid or overlapping prefix sources")
    if arm == "l3_self":
        if (
            obj["model"] != MODELS[key]
            or obj["source"] != "hybridgym_train_recovered"
            or not set(sources) <= set(train)
            or obj["train_sha256"] != sha(DATA / "train.txt")
        ):
            raise ValueError("self bank must come from this model's training recoveries")
    elif obj["source"] != "swe_verified_train" or len(sources) != 31 or set(sources) & set(train):
        raise ValueError("expected the shared Verified training bank")
    prefix = path.read_text()
    lines = prefix.splitlines()
    order = list(EXPECTED_STAGES.values())
    names = [line.partition(" — ")[0] for line in lines[2:-1]]
    if (
        not names
        or len(prefix) > MAX_PREFIX_CHARS
        or prefix != prefix.strip()
        or lines[0] != "## Training-derived conditional repair gates"
        or not lines[-1].startswith("STOP — ")
        or any(x not in order for x in names)
        or names != [x for x in order if x in names]
        or (arm == "l3_shared" and names != order)
    ):
        raise ValueError("invalid VEP prefix")
    return prefix, sha(folder / "manifest.json")


def build_self(key, train, test):
    """Render training-only gates from the actual successful guidance using VEP routing."""
    from build_vep_library import _classify, _dependency_routes, _correction_routes
    from vep_injector import (
        EXPECTED_STAGES,
        EXPECTED_ALGORITHM,
        EXPECTED_COMPLETION_RULE,
        EXPECTED_PROTOCOL_INSTRUCTION,
    )
    from vep_card_instructions import read_cards
    from hybridgym_methods import completed, verify_frozen
    from hybridgym_runtime import verdict, load_dataset

    verify_frozen(key, train, test)
    data, train_ids, test_ids = load_dataset()
    if train_ids != train or test_ids != test:
        raise ValueError("split changed")
    folder = prefix_path(key, "l3_self")
    if folder.exists():
        return read_prefix(key, "l3_self", train, test)
    cards, digest = read_cards(EXPECTED_STAGES)
    used = set()
    sources = {}
    for case in train:
        row = completed(key, "skills_training", case)
        if row["verdict"] != "correct" or not row.get("bounded_rounds"):
            continue
        if (
            row["instance_id"] != case
            or row["model"] != MODELS[key]
            or not row["probe_ran"]
            or verdict(data[case], row["test_result"]["git_patch"]) != "correct"
        ):
            raise ValueError("training evidence mismatch")
        job = ROOT / "runs" / key / "skills_training" / "jobs" / case
        n = row["bounded_rounds"][-1]["round"]
        report = json.loads((job / f"analysis_round{n}.json").read_text())
        feedback = (job / f"feedback_round{n}.txt").read_text()
        diagnosis = report["mechanism_explanation"]
        mechanisms, _ = _classify(diagnosis)
        if not mechanisms:
            continue
        try:
            links, deps = _dependency_routes(diagnosis, mechanisms)
            routed, _, _ = _correction_routes(feedback, deps)
        except ValueError:
            continue
        selected = [m for m in links if any(routed.get(d) for d in links[m])]
        if selected:
            used.update(selected)
            sources[case] = selected
    if not sources:
        raise ValueError("no supported train recoveries for self bank")
    text = "\n".join(
        [
            "## Training-derived conditional repair gates",
            EXPECTED_PROTOCOL_INSTRUCTION,
            *(f"{stage} — {cards[k]}" for k, stage in EXPECTED_STAGES.items() if k in used),
            "STOP — " + EXPECTED_COMPLETION_RULE,
        ]
    )
    folder.mkdir(parents=True)
    (folder / "prefix.txt").write_text(text)
    save(
        folder / "manifest.json",
        dict(
            arm="l3_self",
            algorithm=EXPECTED_ALGORITHM,
            source="hybridgym_train_recovered",
            model=MODELS[key],
            train_sha256=sha(DATA / "train.txt"),
            source_task_ids=sorted(sources),
            evidence=sources,
            registry_sha256=digest,
            frozen=True,
            prefix_sha256=sha(folder / "prefix.txt"),
        ),
    )
    return read_prefix(key, "l3_self", train, test)
