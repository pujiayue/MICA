"""SWE-bench method router. Supply the selected cohort and the matching artifacts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from mirca.critical_agent.skill_policy import MAIN_CUTOFF, SENSITIVITY_CUTOFFS, K_GRID, STEP_GRID

NAMES = {
    "AgentTracer": ("agenttracer", "agentracer"),
    "LLMJudge": ("llm_judge", "llm_judge"),
    "AdaMAST": ("adamast", "adamast"),
}
METHODS = [
    "Base",
    *NAMES,
    *("L1-" + name for name in NAMES),
    *("L3-from-" + name for name in NAMES),
    "L3-own",
    "L3-shared",
]


# Canonical paper names are accepted at the boundary. The internal keys keep
# existing diagnosis ledgers and signed training artifacts readable.
PAPER_METHODS = {
    "Base": "Base",
    "AgenTracer": "AgentTracer",
    "LLM-as-Judge": "LLMJudge",
    "AdaMAST": "AdaMAST",
    "AgenTracer+MRR": "L1-AgentTracer",
    "LLM-as-Judge+MRR": "L1-LLMJudge",
    "AdaMAST+MRR": "L1-AdaMAST",
    "VEP-Self": "L3-own",
    "VEP-Shared": "L3-shared",
    "VEP-from-AgenTracer": "L3-from-AgentTracer",
    "VEP-from-LLM-as-Judge": "L3-from-LLMJudge",
    "VEP-from-AdaMAST": "L3-from-AdaMAST",
}


def command(args):
    def need(name):
        value = getattr(args, name)
        if not value:
            raise ValueError("missing --" + name.replace("_", "-"))
        return str(value)

    method = args.method
    dataset = "swebench_" + args.dataset
    output = args.output_dir
    executable = [sys.executable]
    tasks = need("tasks")
    if method == "Base" or method.startswith("L3-"):
        return executable + [
            str(HERE / "run_vep.py"),
            "--config",
            str(args.config),
            "--tasks",
            tasks,
            "--source",
            "Base" if method == "Base" else method[3:].removeprefix("from-"),
            "--select",
            str(args.select),
            "--benchmark",
            dataset,
            *([] if method == "Base" else ["--library-dir", need("library_dir")]),
            "--output-dir",
            str(output),
        ]
    common = executable + [
        str(HERE / "run_ca_rewind_loop.py"),
        "--config",
        str(args.config),
        "--task-metadata",
        tasks,
        "--output-dir",
        str(output),
    ]
    if method == "AdaMAST" and args.dataset == "lite":
        return executable + [
            str(
                HERE.parent
                / "experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py"
            ),
            "--config",
            str(args.config),
            "--tasks-json",
            tasks,
            "--test-ids",
            str(args.select),
            "--forbidden-test-ids",
            need("all_test_ids"),
            "--taxonomy",
            need("taxonomy"),
            "--benchmark",
            dataset,
            "--output-dir",
            str(output),
        ]
    common += [
        "--traj-dir",
        need("trajectories"),
        "--task-file",
        str(args.select),
        "--library",
        "",
        "--max-rounds",
        "3",
        "--act-max-iterations",
        str(getattr(args, "steps", 500)),
        "--rewind-temperature",
        "1.0",
        "--rewind-output-dir",
        str(output / "rewind"),
    ]
    if args.dataset == "lite":
        common.append("--swebench-only")
    if method in NAMES:
        common += ["--feedback-baseline", NAMES[method][0]]
        if method in {"AgentTracer", "LLMJudge"}:
            common.append("--no-rediagnose")
            if getattr(args, "localizations", None):
                common += ["--reuse-diagnoses-from", str(args.localizations)]
        if method == "AdaMAST":
            common += ["--adaptive-taxonomy", need("taxonomy"), "--no-rediagnose"]
        return common
    return common + [
        "--method-contract",
        method,
        "--locator",
        NAMES[method[3:]][1],
        "--reuse-localizations-from",
        need("localizations"),
        *(
            ["--resume-results", str(output / "results.jsonl")]
            if (output / "results.jsonl").is_file()
            else []
        ),
        "--freeze-skills",
        "--skills-dir",
        need("skills_dir"),
        "--memory-dir",
        need("memory_dir"),
        "--require-faiss-skills",
        "--skill-retrieval-top-k",
        str(getattr(args, "skill_k", 3)),
        "--evidence",
        getattr(args, "evidence", "full"),
        "--skill-min-similarity",
        f"{getattr(args, 'cutoff', MAIN_CUTOFF):.2f}",
        *(
            ["--source-ablation", str(args.source_ablation)]
            if getattr(args, "source_ablation", None)
            else []
        ),
        "--mi-calibration",
        need("mi_calibration"),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", type=lambda x: PAPER_METHODS.get(x, x), choices=METHODS,
        metavar="{" + ",".join(PAPER_METHODS) + "}")
    p.add_argument("--dataset", required=True, choices=["lite", "verified"])
    for key in (
        "config",
        "select",
        "output-dir",
        "tasks",
        "trajectories",
        "taxonomy",
        "all-test-ids",
        "localizations",
        "skills-dir",
        "memory-dir",
        "mi-calibration",
        "library-dir",
    ):
        p.add_argument("--" + key, type=Path, required=key in ("config", "select", "output-dir"))
    p.add_argument("--steps", type=int, choices=STEP_GRID, default=500)
    p.add_argument("--skill-k", type=int, choices=K_GRID, default=3)
    p.add_argument(
        "--cutoff", type=float, default=MAIN_CUTOFF, choices=(*SENSITIVITY_CUTOFFS, MAIN_CUTOFF)
    )
    p.add_argument(
        "--evidence",
        choices=("full", "llm-only", "mi-only", "skills-only", "monitor"),
        default="full",
    )
    p.add_argument("--source-ablation", type=Path)
    p.add_argument("--train-ids", type=Path)
    p.add_argument("--dry-run", action="store_true", help="print routing only")
    args = p.parse_args()
    try:
        cmd = command(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.source_ablation and (
        args.method != "L1-AgentTracer"
        or args.dataset != "lite"
        or args.cutoff != MAIN_CUTOFF
        or args.steps != 500
        or args.skill_k != 3
        or args.evidence != "full"
    ):
        p.error("the Appendix D arms share AgenTracer+MRR, k=3, cutoff=0.30 and 500 steps")
    if not args.method.startswith("L1-") and (
        args.cutoff != MAIN_CUTOFF or args.skill_k != 3 or args.evidence != "full"
    ):
        p.error("skill retrieval and evidence variants require MRR")
    if args.dry_run:
        print(json.dumps(cmd))
        return
    if args.method.startswith("L1-"):
        from scripts.study_protocol import validate_inputs

        validate_inputs(args)
    monitor = args.method == "AdaMAST" and args.dataset == "lite"
    if (args.method in NAMES and not monitor) or args.method.startswith("L1-"):
        ids = json.loads(args.select.read_text())
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            p.error("recovery cohort must be a non-empty JSON list of unique IDs")
    if args.method in {"AgentTracer", "L1-AgentTracer"}:
        import yaml
        from mirca.error_locator.agentracer import identity

        cfg = yaml.safe_load(args.config.read_text())["llm"]["agentracer"]
        receipt = args.output_dir / "attribution.json"
        fingerprint = {
            "locator": identity(cfg),
            "arm": args.method,
            "dataset": args.dataset,
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "cohort_sha256": hashlib.sha256(args.select.read_bytes()).hexdigest(),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if receipt.exists():
            if json.loads(receipt.read_text()) != fingerprint:
                p.error("attribution run identity mismatch, use a new output directory")
        elif any(x.name != "protocol.json" for x in args.output_dir.iterdir()):
            p.error("unidentified previous run, use a new output directory")
        else:
            with receipt.open("x") as out:
                json.dump(fingerprint, out, indent=2)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE.parent), str(HERE), *filter(None, [env.get("PYTHONPATH")])]
    )
    env.update(
        MIRCA_FORMAL_SWE="1",
        MIRCA_OFFICIAL_TESTSPEC_VALIDATION="1",
        MIRCA_REQUIRE_OFFICIAL_INSTANCE_IMAGE="1",
        MIRCA_BUILDKIT_VALIDATION="1",
    )
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
