#!/usr/bin/env python3
"""Reproduce the historical methods now named old_L2 and old_L3.

This launcher deliberately excludes the retired E58 step-skill algorithms.
old_L2 is the frozen train-calibrated entropy/environment gate followed by
external CA+skills+MI and exact same-step restoration. Formal L3 injects one
selective frozen L1 experience bundle before the case and performs no runtime
evolution or rewind.

``formal_l2``/``formal_l3`` remain accepted as storage-compatible aliases, but
METHOD_IDENTITY always records ``old_L2``/``old_L3``. New L2 has a separate
2026-09-17 transactional entry and never calls this implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


PROJECT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = (
    Path(os.environ["MICA_TRAIN_ROOT"])
    if os.environ.get("MICA_TRAIN_ROOT")
    else PROJECT / "runtime/artifacts/training"
)
RUNTIME_PREFIX = os.environ.get("MICA_RUNTIME_TAG_PREFIX", "43376f1-7645fe5")
AGENT_OCI_RECORD_ROOT = Path(
    os.environ.get("MICA_AGENT_OCI_RECORD_ROOT", "")
) if os.environ.get("MICA_AGENT_OCI_RECORD_ROOT") else None
AGENT_IMAGE = os.environ.get(
    "OPENHANDS_EVAL_AGENT_SERVER_IMAGE", "ghcr.io/openhands/eval-agent-server"
)
FORWARD_ENV = [
    "LITELLM_LOCAL_MODEL_COST_MAP", "PIP_NO_INDEX", "UV_OFFLINE",
    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "npm_config_offline",
    "YARN_ENABLE_NETWORK", "CARGO_NET_OFFLINE", "GIT_TERMINAL_PROMPT",
    "NO_PROXY", "no_proxy", "OPENHANDS_SUPPRESS_BANNER",
]


def load_container_model_forwarders() -> dict[int, str]:
    """Load ``host_port=url`` mappings without committing cluster addresses."""
    mappings: dict[int, str] = {}
    raw = os.environ.get("MICA_CONTAINER_MODEL_FORWARDERS", "")
    for item in (part.strip() for part in raw.split(",") if part.strip()):
        try:
            port_text, url = item.split("=", 1)
            port = int(port_text)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                "MICA_CONTAINER_MODEL_FORWARDERS must use port=http://host:port/v1"
            ) from exc
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise RuntimeError(f"invalid container model forwarder: {item}")
        if parsed.hostname in {"localhost", "127.0.0.1"}:
            raise RuntimeError(f"container forwarder cannot use loopback: {item}")
        mappings[port] = url.rstrip("/")
    return mappings


CONTAINER_MODEL_FORWARDERS = load_container_model_forwarders()

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))


def load_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(payload, list) or not all(isinstance(value, str) for value in payload):
        raise ValueError(f"select must be a JSON list or one ID per line: {path}")
    if not payload or len(payload) != len(set(payload)):
        raise ValueError(f"select is empty or contains duplicate IDs: {path}")
    return payload


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def latest_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = str(row.get("task_id") or row.get("instance_id") or "")
        if task_id:
            rows[task_id] = row
    return rows


def write_predictions(results: Path, output: Path, model_name: str) -> None:
    rows = latest_rows(results)
    predictions = []
    for task_id, row in sorted(rows.items()):
        # A successful runner return is not a SWE-bench prediction.  The old
        # launcher treated ``error is None`` as completion and consequently
        # exported empty patches.  Keep empty attempts in the audit journal,
        # but never admit them to an evaluator input.
        if not generation_finished(row):
            continue
        predictions.append({
            "instance_id": task_id,
            "model_patch": str(row.get("final_patch") or ""),
            "model_name_or_path": model_name,
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    os.replace(temporary, output)


def generation_finished(row: dict[str, Any]) -> bool:
    """A case is complete only when it has a non-empty patch."""
    return (
        row.get("generation_complete") is True
        and bool(str(row.get("final_patch") or "").strip())
    )


def empty_patch_attempt_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id and row.get("final_failure_reason") in {
            "empty_patch_retry_required", "empty_patch_retry_exhausted",
        }:
            counts[task_id] = counts.get(task_id, 0) + 1
    return counts


def task_instruction(repo_path: str, problem_statement: str, attempt: int) -> str:
    """Build the benchmark action contract without changing model sampling."""
    retry = ""
    if attempt > 1:
        retry = (
            f"\nThis is implementation attempt {attempt}; the preceding attempt ended "
            "without a patch. Re-check the issue and take a concrete edit action.\n"
        )
    if attempt > 5:
        retry += (
            "Previous attempts spent too many actions browsing without producing a "
            "change. Within the first 8 tool actions, identify the best-supported "
            "target and make a minimal source-code edit. Do not keep exploring "
            "indefinitely; if tests cannot run, still submit the reasoned fix.\n"
        )
    return (
        f"The isolated repository is already available at {repo_path}. "
        "This is a SWE-bench software-repair task, not a question-answering task. "
        "Implement the requested fix in the repository source code. For file-editor "
        "tools, always use absolute paths under the repository above; for terminal "
        "commands, change to that exact directory first. Do not use the network or "
        "install packages. If the host Python environment cannot run a repository "
        "test, continue with static inspection and the source-code fix instead of "
        "stopping. Before finishing, inspect git diff and ensure the submitted patch "
        "is non-empty. Do not run git commit; the evaluator captures the working-tree "
        "change. Do not finish with only an explanation."
        f"{retry}\nIssue to fix:\n{problem_statement}"
    )


def capture_patch_against_base(worktree: str, base_commit: str) -> str:
    """Capture all task changes even if the agent advanced ``HEAD``.

    Agents occasionally run ``git commit``.  A conventional ``git diff HEAD``
    then returns an empty patch despite a real repository change.  The SWE task
    base commit is immutable, so compare the index to that commit after staging
    every tracked/untracked change in the disposable task worktree.
    """
    if not worktree or not base_commit:
        return ""
    staged = subprocess.run(
        ["git", "add", "-A"], cwd=worktree, capture_output=True, text=True,
        timeout=60, check=False,
    )
    if staged.returncode != 0:
        return ""
    diff = subprocess.run(
        ["git", "diff", "--cached", "--binary", base_commit, "--"],
        cwd=worktree, capture_output=True, text=True, timeout=60, check=False,
    )
    return diff.stdout if diff.returncode == 0 else ""


def agent_image(instance_id: str) -> str:
    if AGENT_OCI_RECORD_ROOT is not None:
        record = AGENT_OCI_RECORD_ROOT / f"{instance_id}.digest"
        if not record.is_file():
            raise RuntimeError(f"missing audited agent OCI record: {record}")
        fields = record.read_text(encoding="utf-8").split()
        if len(fields) < 2 or not fields[1].startswith(
            "ghcr.io/openhands/eval-agent-server:"
        ):
            raise RuntimeError(f"invalid audited agent OCI record: {record}")
        return fields[1]
    repo, name = instance_id.split("__", 1)
    custom = f"sweb.eval.x86_64.{repo}_1776_{name}".lower()
    return f"{AGENT_IMAGE}:{RUNTIME_PREFIX}-{custom}-source-minimal"


def image_exists(image: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=30, check=False,
    )
    return result.returncode == 0


def endpoint_entropy_preflight(config: dict[str, Any]) -> None:
    import openai

    act = config["llm"]["act_agent"]
    client = openai.OpenAI(
        base_url=act["base_url"], api_key=act.get("api_key", "token-mica"), timeout=30,
    )
    response = client.completions.create(
        model=str(act["model"]).split("/", 1)[-1],
        prompt="Task: inspect a repository. Next action:",
        max_tokens=1, temperature=0.0, logprobs=20,
    )
    choice = response.choices[0]
    top = choice.logprobs.top_logprobs if choice.logprobs else None
    if not top or not top[0]:
        raise RuntimeError("formal L2 endpoint returned no live top-k logprobs")


def docker_act_config(config: dict[str, Any]) -> dict[str, Any]:
    """Map a host-loopback vLLM URL to its audited container forwarder."""
    act = dict(config["llm"]["act_agent"])
    parsed = urlparse(str(act.get("base_url") or ""))
    if parsed.hostname in {"localhost", "127.0.0.1"}:
        forward = CONTAINER_MODEL_FORWARDERS.get(parsed.port or 80)
        if forward is None:
            raise RuntimeError(
                f"no audited container forwarder for host endpoint {act.get('base_url')}"
            )
        act["base_url"] = forward
    if urlparse(str(act.get("base_url") or "")).hostname in {
        "localhost", "127.0.0.1",
    }:
        raise RuntimeError("Docker ActAgent must not use container loopback")
    return act


def build_l2(config: dict[str, Any], trained: Path):
    from mica.evaluation.three_layer_scheduler import (
        L2CriticalMonitor, L2RuntimeScheduler, L2TriggerConfig,
        L3ExperienceInjector,
    )
    from run_ca_rewind_loop import build_critical_agent

    endpoint_entropy_preflight(config)
    experience = L3ExperienceInjector(
        trained / "l1_experience/library.json",
        manifest_path=trained / "l1_experience/frozen_manifest.json",
        require_formal_manifest=True,
        strict_holdout=True,
    )
    ca = build_critical_agent(
        config,
        skills_dir=str(trained / "skills"),
        # Formal L2 uses only its explicit frozen experience/skills/MI paths;
        # the historical generic GEP injector is deliberately disabled.
        library_path=None,
        memory_dir=str(trained / "memory"),
        use_contrastive_memory=False,
        require_real_mi_hooks=True,
        skill_retrieval_top_k=3,
        require_faiss_skills=True,
    )
    trigger = L2TriggerConfig.from_frozen_manifest(
        trained / "l2_calibration/frozen_entropy_threshold.json"
    )
    scheduler = L2RuntimeScheduler(trigger)
    entropy_probe = ca.probes.get("get_logits_entropy")
    monitor = L2CriticalMonitor(ca, experience)
    return scheduler, entropy_probe, monitor


def build_l3(trained: Path):
    from mica.evaluation.three_layer_scheduler import L3ExperienceInjector

    return L3ExperienceInjector(
        trained / "l1_experience/library.json",
        manifest_path=trained / "l1_experience/frozen_manifest.json",
        require_formal_manifest=True,
        strict_holdout=True,
    )


def prepare_workspace(workspace, task: dict[str, Any]) -> str:
    repo_name = str(task["repo"]).rstrip("/").rsplit("/", 1)[-1]
    repo_path = f"/workspace/{repo_name}"
    setup = workspace.execute_command(
        f"mkdir -p {repo_path} && cp -r /testbed/. {repo_path}", timeout=300.0
    )
    if setup.exit_code != 0:
        raise RuntimeError(f"workspace copy failed: {setup.stderr}")
    reset = workspace.execute_command(
        f"git reset --hard {task['base_commit']}", cwd=repo_path, timeout=60.0
    )
    if reset.exit_code != 0:
        raise RuntimeError(f"workspace reset failed: {reset.stderr}")
    return repo_path


def run_task(
    *, method: str, task: dict[str, Any], config: dict[str, Any], trained: Path,
    out_dir: Path, l2_components=None, l3_injector=None, attempt: int = 1,
) -> dict[str, Any]:
    from openhands.workspace import DockerWorkspace
    from openhands.sdk.workspace import LocalWorkspace
    from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner

    task_id = str(task["instance_id"])
    image = agent_image(task_id)
    started = time.time()
    if not image_exists(image) and os.environ.get("MICA_DIRECT_OCI_TESTBED") != "1":
        return {
            "task_id": task_id, "method_id": method,
            "generation_complete": False, "infrastructure_error": "runtime_image_missing",
            "runtime_image": image, "elapsed_s": 0.0,
        }

    buildkit_only = os.environ.get("MICA_BUILDKIT_ONLY", "0") == "1"
    # Yingboyun's non-privileged machines expose Docker only for BuildKit.
    # Reuse the same audited image-to-local-worktree path as formal L1 instead
    # of instantiating DockerWorkspace (which necessarily calls docker run).
    act_config = (
        dict(config["llm"]["act_agent"])
        if buildkit_only
        else docker_act_config(config)
    )
    # Formal L2/L3 consume the trained artifacts only through their explicit
    # algorithm paths. Disable ActAgent's generic historical skill injector.
    act_config["skills_evolution"] = {"enabled": False}
    dual_kwargs: dict[str, Any] = {}
    if method == "old_L2":
        scheduler, entropy_probe, monitor = l2_components
        dual_kwargs.update(
            formal_l2=True,
            l2_runtime_scheduler=scheduler,
            l2_entropy_probe=entropy_probe,
            l2_ca_monitor=monitor,
        )
    dual = DualAgentRunner(DualAgentConfig(
        act_config=act_config,
        critical_config=dict(config["llm"].get("critical_agent") or act_config),
        max_interventions=0,
        enable_generic_step_checker=False,
        harmony_tool_name_compat=method == "L3",
        **dual_kwargs,
    ))

    prefix = ""
    experience_names: tuple[str, ...] = ()
    if method in {"old_L3", "L3"}:
        bundle = l3_injector.build_for_case(task_id, str(task["problem_statement"]))
        prefix = bundle.instructions
        experience_names = bundle.experience_names

    os.environ.update({
        "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PIP_NO_INDEX": "1",
        "UV_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "npm_config_offline": "true", "YARN_ENABLE_NETWORK": "0",
        "CARGO_NET_OFFLINE": "true", "GIT_TERMINAL_PROMPT": "0",
        "OPENHANDS_SUPPRESS_BANNER": "1", "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
    })
    local_worktree = ""
    base_relative_patch = ""

    def run_in_workspace(workspace, repo_path: str):
        instruction = task_instruction(
            repo_path, str(task["problem_statement"]), attempt,
        )
        return dual.run(
            task_id=task_id,
            task_description=instruction,
            workspace=workspace,
            workspace_cwd=repo_path,
            benchmark=(
                "swebench_verified" if "verified" in str(trained) else "swebench_lite"
            ),
            split="test",
            pre_case_prefix=prefix,
        )

    try:
        if buildkit_only:
            from run_ca_rewind_loop import (
                cleanup_workspace as cleanup_exported_workspace,
                prepare_workspace as prepare_exported_workspace,
            )

            local_worktree = prepare_exported_workspace(
                repo=str(task["repo"]),
                base_commit=str(task["base_commit"]),
                task_unique_id=f"{task_id}_{method}",
                instance_id=task_id,
            )
            with LocalWorkspace(working_dir=local_worktree) as workspace:
                result = run_in_workspace(workspace, local_worktree)
            base_relative_patch = capture_patch_against_base(
                local_worktree, str(task["base_commit"]),
            )
        else:
            with DockerWorkspace(
                server_image=image,
                working_dir="/workspace",
                forward_env=FORWARD_ENV,
                health_check_timeout=300.0,
            ) as workspace:
                repo_path = prepare_workspace(workspace, task)
                result = run_in_workspace(workspace, repo_path)
    except Exception as exc:
        return {
            "task_id": task_id, "method_id": method,
            "generation_complete": False,
            "infrastructure_error": f"workspace_or_runner_failed: {exc}",
            "runtime_image": image, "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        if local_worktree:
            cleanup_exported_workspace(local_worktree)

    patch = base_relative_patch or str(result.final_patch or "")
    generation_complete = result.error is None and bool(patch.strip())
    return {
        "task_id": task_id,
        "method_id": method,
        "generation_complete": generation_complete,
        "final_failure_reason": (
            None if generation_complete else (
                "empty_patch_retry_required"
                if result.error is None else "runner_error"
            )
        ),
        "empty_patch_attempt": attempt if not patch.strip() else 0,
        "final_patch": patch,
        "trajectory_id": result.trajectory_id,
        "trajectory_path": result.trajectory_path,
        "total_steps": result.total_steps,
        "runner_finished": result.success,
        "runner_error": result.error,
        "l2_interventions": result.l2_interventions,
        "injected_experiences": list(experience_names),
        "pre_case_chars": len(prefix),
        "online_mi_enabled": False if method in {"old_L3", "L3"} else True,
        "transport_revision": "harmony_registered_tool_name_v1" if method == "L3" else "historical",
        "runtime_image": image,
        "workspace_transport": (
            "buildkit_exported_local" if buildkit_only else "docker_workspace"
        ),
        "patch_capture": (
            "index_vs_task_base_commit" if base_relative_patch
            else "runner_final_patch"
        ),
        "runtime_tag_prefix": RUNTIME_PREFIX,
        "elapsed_s": round(time.time() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=("old_L2", "old_L3", "formal_l2", "formal_l3", "L3"),
        required=True,
    )
    parser.add_argument("--dataset", choices=("swe_verified", "swe_lite"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="",
        help="Stable prediction identity; defaults to <served-model>-<method>-<dataset>.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--stop-file", type=Path,
        help="Finish the current case, then yield before admitting another case.",
    )
    parser.add_argument(
        "--max-empty-patch-retries", type=int, default=5,
        help=(
            "Fresh-workspace attempts allowed for an empty patch. Exhausted cases "
            "remain incomplete and are never exported to official evaluation."
        ),
    )
    args = parser.parse_args()
    args.method = {"formal_l2": "old_L2", "formal_l3": "old_L3"}.get(
        args.method, args.method
    )
    if args.max_empty_patch_retries < 1:
        raise SystemExit("max-empty-patch-retries must be at least 1")

    audited_docker_hosts = {
        value.strip()
        for value in os.environ.get("MICA_AUDITED_DOCKER_HOSTS", "").split(",")
        if value.strip()
    }
    docker_host = os.environ.get("DOCKER_HOST", "")
    if not audited_docker_hosts or docker_host not in audited_docker_hosts:
        raise SystemExit(
            "formal online MICA requires DOCKER_HOST to occur in "
            "MICA_AUDITED_DOCKER_HOSTS"
        )

    trained = TRAIN_ROOT / args.dataset
    required = (
        trained / ".skills_training_complete",
        trained / "frozen_manifest.json",
        trained / "l1_experience/library.json",
        trained / "l1_experience/frozen_manifest.json",
    )
    if args.method == "old_L2":
        required += (trained / "l2_calibration/frozen_entropy_threshold.json",)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing frozen train-only artifacts: " + ", ".join(missing))

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    served_model = str(config["llm"]["act_agent"]["model"]).removeprefix("openai/")
    prediction_model = args.model_name or f"{served_model}-{args.method}-{args.dataset}"
    tasks = {str(row["instance_id"]): row for row in read_json(args.tasks)}
    selected = load_ids(args.select)
    unknown = [task_id for task_id in selected if task_id not in tasks]
    if unknown:
        raise SystemExit(f"selected IDs absent from frozen task metadata: {unknown[:5]}")
    if args.limit:
        selected = selected[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = args.output_dir / "results.jsonl"
    predictions = args.output_dir / "predictions.jsonl"
    identity = {
        "schema_version": 1,
        "protocol_id": "skills_train_mini50_protocol_20260824",
        "method_id": args.method,
        "dataset": args.dataset,
        "retired_ambiguous_method": False,
        "runtime": "prewarmed_swebench_agent_server",
        "algorithm": "frozen_experience_pre_case" if args.method in {"old_L3", "L3"} else "old_online_l2",
        "online_mi_enabled": args.method == "old_L2",
        "historical_results_reused": False,
    }
    (args.output_dir / "METHOD_IDENTITY.json").write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    l2_components = build_l2(config, trained) if args.method == "old_L2" else None
    l3_injector = build_l3(trained) if args.method in {"old_L3", "L3"} else None
    completed = {
        task_id for task_id, row in latest_rows(results).items()
        if generation_finished(row)
    }
    empty_attempts = empty_patch_attempt_counts(results)
    for index, task_id in enumerate(selected, 1):
        if args.stop_file is not None and args.stop_file.is_file():
            print(
                f"bounded handoff requested by {args.stop_file}; "
                "yielding before the next case",
                flush=True,
            )
            break
        if task_id in completed:
            continue
        attempt = empty_attempts.get(task_id, 0)
        while attempt < args.max_empty_patch_retries:
            attempt += 1
            print(
                f"[{index}/{len(selected)}] {args.method} {args.dataset} {task_id} "
                f"attempt={attempt}/{args.max_empty_patch_retries}",
                flush=True,
            )
            row = run_task(
                method=args.method, task=tasks[task_id], config=config, trained=trained,
                out_dir=args.output_dir, l2_components=l2_components,
                l3_injector=l3_injector, attempt=attempt,
            )
            if (
                not str(row.get("final_patch") or "").strip()
                and row.get("infrastructure_error")
            ):
                # Infrastructure failures are not semantic empty-patch attempts.
                attempt -= 1
            elif not str(row.get("final_patch") or "").strip():
                empty_attempts[task_id] = attempt
            if (
                attempt >= args.max_empty_patch_retries
                and row.get("final_failure_reason") == "empty_patch_retry_required"
            ):
                row["final_failure_reason"] = "empty_patch_retry_exhausted"
            append_jsonl(results, row)
            write_predictions(results, predictions, prediction_model)
            print(
                f"  complete={row.get('generation_complete')} patch={len(row.get('final_patch') or '')} "
                f"error={row.get('infrastructure_error') or row.get('runner_error') or ''}",
                flush=True,
            )
            if generation_finished(row) or row.get("infrastructure_error"):
                break

    final = latest_rows(results)
    done = sum(generation_finished(final.get(task_id, {})) for task_id in selected)
    missing_count = len(selected) - done
    summary = {
        **identity, "selected": len(selected), "generation_complete": done,
        "generation_missing": missing_count, "predictions": str(predictions),
        "official_status": "pending_external_official_evaluator",
    }
    (args.output_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if missing_count:
        return 10
    (args.output_dir / ".generation_complete").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
