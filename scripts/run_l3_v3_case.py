"""Single-case r0016 runner. Each worker runs in its own process."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import yaml
from l3_v3_injector import L3V3Injector
from l3_case_core_v3 import run_task
from l3_system_prompt_delivery_20260929 import install


def validate_source(manifest, source, target_model, benchmark):
    if not manifest.get("frozen") or manifest.get("split_role") != "train":
        raise ValueError("a frozen training library is required")
    methods = manifest.get("source_methods", [])
    if not methods:
        raise ValueError("missing L1 source methods")
    if source == "own":
        if (
            manifest.get("source_model", "").lower() != target_model.lower()
            or manifest.get("source_benchmark") != benchmark
        ):
            raise ValueError("own library must match both benchmark and model")
    elif source == "shared":
        if (
            manifest.get("source_model", "").lower() != "gpt-oss-20b"
            or manifest.get("source_benchmark") != "swebench_verified"
        ):
            raise ValueError("shared r0016 requires the GPT-OSS Verified training source")
        if set(methods) != {"L1-AgentTracer", "L1-LLMJudge"}:
            raise ValueError("shared r0016 requires the mixed AT/Judge source")
    elif set(methods) != {"L1-" + source}:
        raise ValueError("library provenance does not match requested L1 source")


class NoExperience:
    variant = "baseline"

    def build_for_case(self, case_id, case_context):
        from l3_campaign_injector import L3V2Bundle

        return L3V2Bundle(case_id, "", (), (), {}, {})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "tasks", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--task-id", required=True)
    p.add_argument("--benchmark", choices=["swebench_lite", "swebench_verified"], required=True)
    p.add_argument(
        "--source",
        choices=["Base", "own", "shared", "AgentTracer", "LLMJudge", "AdaMAST"],
        required=True,
    )
    p.add_argument("--library-dir", type=Path)
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+__[A-Za-z0-9_.-]+", a.task_id):
        p.error("invalid case ID")
    cfg = yaml.safe_load(a.config.read_text())
    act = cfg["llm"]["act_agent"]
    if act.get("act_max_iterations", 500) != 500:
        p.error("SWE r0016 requires 500 Act steps")
    act["act_max_iterations"] = 500
    tasks = [t for t in json.loads(a.tasks.read_text()) if t["instance_id"] == a.task_id]
    if len(tasks) != 1:
        p.error("expected one matching task")
    if a.source == "Base":
        if a.library_dir:
            p.error("Base has no experience library")
        injector = NoExperience()
    else:
        if not a.library_dir:
            p.error("experience library required")
        path = a.library_dir / "manifest.json"
        validate_source(
            json.loads(path.read_text()),
            a.source,
            act["model"].removeprefix("openai/").rsplit("/", 1)[-1],
            a.benchmark,
        )
        injector = L3V3Injector(a.library_dir / "library.json", path)
    folder = a.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "started").touch(exist_ok=False)
    install(folder, base=a.source == "Base")
    with tempfile.TemporaryDirectory(dir=folder) as cache:
        os.environ["MICA_REPO_CACHE"] = cache
        os.environ["MICA_AUTO_RESTORE_AGENT_IMAGE"] = "1"
        row = run_task(tasks[0], cfg, injector, folder, benchmark=a.benchmark)
    row.update(benchmark=a.benchmark, model_id=act["model"], source=a.source)
    with (folder / "result.json").open("x") as out:
        json.dump(row, out)


if __name__ == "__main__":
    main()
