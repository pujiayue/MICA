#!/usr/bin/env python3
"""Run the AdaMAST-inspired adaptive-taxonomy monitor comparison arm.

This is a runtime-monitor baseline, not a post-failure rewind baseline.  The
same Act model consumes a frozen taxonomy at three checkpoints and emits a
patch that can be passed to the standard SWE-bench Docker evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml


# Local vLLM endpoints must bypass inherited VPN/SOCKS settings.  This mirrors
# the already-validated rewind runner; without it LiteLLM tries to construct a
# SOCKS transport before the first model action.
for _proxy_var in (
    "all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
    "https_proxy", "HTTPS_PROXY",
):
    os.environ.pop(_proxy_var, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXP_ROOT = PROJECT_ROOT / "experiments" / "final_3layer"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
SDK_ROOT = PROJECT_ROOT / "third_party" / "software-agent-sdk"
sys.path.insert(0, str(SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(SDK_ROOT / "openhands-tools"))

from mirca.evaluation.adaptive_failure_monitor import (  # noqa: E402
    AdaptiveFailureRuntimeMonitor,
    AdaptiveFailureTaxonomy,
    canonical_id_sha256,
)
from mirca.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner  # noqa: E402
from run_ca_rewind_loop import (  # noqa: E402
    cleanup_workspace as _formal_cleanup_workspace,
    prepare_workspace as _formal_prepare_workspace,
)


HOST_REPO_CACHE = Path("/tmp/swebench_repos_adaptive_monitor")
_locks: dict[str, threading.Lock] = {}
_docker_images: dict[str, tuple[str, str] | None] = {}


def _docker_hosts() -> list[str]:
    """Return healthy local Docker daemons in deterministic priority order."""
    candidates = [os.environ.get("DOCKER_HOST") or "unix:///var/run/docker.sock"]
    healthy: list[str] = []
    for host in candidates:
        if not host or host in healthy:
            continue
        try:
            probe = subprocess.run(
                ["docker", "-H", host, "info"],
                capture_output=True,
                timeout=20,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            healthy.append(host)
    return healthy


def _parse_test_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return [str(item) for item in parsed] if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            return [value]
    return [str(item) for item in list(value)]


def _read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        return [str(item) for item in json.loads(path.read_text())]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _docker_image_for_task(task: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(daemon, image)`` for an already-built SWE-bench image."""
    instance_id = str(task["instance_id"])
    if instance_id in _docker_images:
        return _docker_images[instance_id]
    encoded = instance_id.replace("__", "_1776_")
    preferred = f"swebench/sweb.eval.x86_64.{encoded}:latest"
    marker = f"sweb.eval.x86_64.{encoded}"
    for host in _docker_hosts():
        inspected = subprocess.run(
            ["docker", "-H", host, "image", "inspect", preferred],
            capture_output=True,
            timeout=30,
        )
        if inspected.returncode == 0:
            located = (host, preferred)
            _docker_images[instance_id] = located
            return located
        listed = subprocess.run(
            ["docker", "-H", host, "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        matches = [line for line in listed.stdout.splitlines() if marker in line]
        if matches:
            located = (host, matches[0])
            _docker_images[instance_id] = located
            return located
    _docker_images[instance_id] = None
    return None


def _prepare_workspace_from_docker(
    task: dict[str, Any], worktree: Path, docker_host: str, image: str
) -> tuple[Path, Path]:
    """Extract the official local `/testbed` when GitHub is unavailable."""
    commit = str(task["base_commit"])
    container = subprocess.run(
        ["docker", "-H", docker_host, "create", image, "sleep", "infinity"],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    ).stdout.strip()
    try:
        worktree.mkdir(parents=True, exist_ok=False)
        copied = subprocess.run(
            ["docker", "-H", docker_host, "cp", f"{container}:/testbed/.", str(worktree)],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        if copied.returncode != 0:
            raise RuntimeError(
                f"failed to extract {task['instance_id']} from {image}: "
                f"{copied.stderr[-1000:]}"
            )
    finally:
        subprocess.run(
            ["docker", "-H", docker_host, "rm", "-f", container],
            capture_output=True,
            timeout=300,
        )
    # Official evaluation images may preserve a gold patch as uncommitted
    # changes. Force a pristine base checkout before giving it to the agent.
    subprocess.run(
        ["git", "-C", str(worktree), "reset", "--hard", "HEAD"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run(
        ["git", "-C", str(worktree), "clean", "-fdx"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    checked_out = subprocess.run(
        ["git", "-C", str(worktree), "checkout", "-f", "--detach", commit],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if checked_out.returncode != 0:
        shutil.rmtree(worktree, ignore_errors=True)
        raise RuntimeError(
            f"local image {image} lacks checkout {commit}: {checked_out.stderr[-1000:]}"
        )
    # Returning the same path identifies this as a self-contained extracted
    # repository rather than a registered worktree of the shared cache.
    return worktree, worktree


def _commit_materialized(repo: Path, commit: str, env: dict[str, str]) -> bool:
    """Check that a cached commit and all archived blobs exist without network."""
    offline_env = dict(env)
    offline_env["GIT_NO_LAZY_FETCH"] = "1"
    try:
        archived = subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", commit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
            env=offline_env,
        )
    except subprocess.TimeoutExpired:
        return False
    return archived.returncode == 0


def _fetch_commit(repo: Path, commit: str, env: dict[str, str]) -> None:
    """Materialize a commit with bounded retries for transient Git transport."""
    errors: list[str] = []
    for attempt in range(1, 4):
        try:
            fetch = subprocess.run(
                [
                    "git", "-C", str(repo), "fetch", "--no-filter",
                    "--depth=1", "origin", commit,
                ],
                capture_output=True,
                text=True,
                timeout=600,
                env=env,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"attempt {attempt}: timeout")
        else:
            if fetch.returncode == 0 and _commit_materialized(repo, commit, env):
                return
            errors.append(f"attempt {attempt}: {fetch.stderr[-1000:]}")
        if attempt < 3:
            time.sleep(5 * attempt)
    raise RuntimeError(
        f"failed to materialize cached repository commit {commit}: "
        + " | ".join(errors)
    )


def _prepare_workspace(task: dict[str, Any]) -> tuple[Path, Path]:
    if os.environ.get("MIRCA_FORMAL_IMAGE_WORKSPACE", "0") == "1":
        worktree = Path(
            _formal_prepare_workspace(
                repo=str(task["repo"]),
                base_commit=str(task["base_commit"]),
                task_unique_id=(
                    f"{task['instance_id']}_adamast_"
                    f"{uuid.uuid4().hex[:8]}"
                ),
                instance_id=str(task["instance_id"]),
            )
        )
        return worktree, worktree
    repo = str(task["repo"])
    commit = str(task["base_commit"])
    repo_name = repo.split("/")[-1]
    base_repo = HOST_REPO_CACHE / repo_name
    worktree = HOST_REPO_CACHE / (
        f"{repo_name}_{commit[:8]}_{task['instance_id']}_{uuid.uuid4().hex[:8]}"
    )
    lock = _locks.setdefault(repo_name, threading.Lock())
    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.noProxy"
    env["GIT_CONFIG_VALUE_0"] = "localhost,127.0.0.1"
    HOST_REPO_CACHE.mkdir(parents=True, exist_ok=True)
    with lock:
        local_image = _docker_image_for_task(task)
        if local_image is not None:
            # Official images are complete and already pinned to the case.
            # Prefer them to a promisor/partial clone, whose checkout would
            # otherwise attempt an unavailable implicit GitHub blob fetch.
            partial_clone = base_repo.exists() and subprocess.run(
                ["git", "-C", str(base_repo), "config", "--bool", "remote.origin.promisor"],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            ).stdout.strip().lower() == "true"
            if not base_repo.exists() or partial_clone:
                docker_host, image = local_image
                try:
                    return _prepare_workspace_from_docker(
                        task, worktree, docker_host, image
                    )
                except (
                    RuntimeError,
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    print(
                        f"[{task['instance_id']}] local image fallback failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
        if not base_repo.exists():
            subprocess.run(
                ["git", "clone", f"https://github.com/{repo}.git", str(base_repo)],
                check=True,
                capture_output=True,
                timeout=600,
                env=env,
            )
        repository_ok = subprocess.run(
            ["git", "-C", str(base_repo), "rev-parse", "--git-dir"],
            capture_output=True,
            timeout=30,
            env=env,
        ).returncode == 0
        if not repository_ok:
            raise RuntimeError(f"invalid or incomplete repository cache: {base_repo}")
        # A previous interrupted checkout can leave an initializing worktree in
        # the repository registry. Prune removable registrations before adding
        # a new, UUID-scoped worktree.
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "prune", "--expire", "now"],
            capture_output=True,
            timeout=60,
            env=env,
        )
        # Do not contact GitHub when the partial-clone cache already contains
        # the complete selected snapshot. This is the common offline path.
        if not _commit_materialized(base_repo, commit, env):
            _fetch_commit(base_repo, commit, env)
        try:
            added = subprocess.run(
                [
                    "git", "-C", str(base_repo), "worktree", "add", "--detach",
                    str(worktree), commit,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            subprocess.run(
                [
                    "git", "-C", str(base_repo), "worktree", "remove",
                    "--force", "--force", str(worktree),
                ],
                capture_output=True,
                timeout=60,
                env=env,
            )
            raise RuntimeError(f"worktree checkout timed out for {task['instance_id']}") from exc
        if added.returncode != 0:
            subprocess.run(
                [
                    "git", "-C", str(base_repo), "worktree", "remove",
                    "--force", "--force", str(worktree),
                ],
                capture_output=True,
                timeout=60,
                env=env,
            )
            raise RuntimeError(
                f"worktree checkout failed for {task['instance_id']}: "
                f"{added.stderr[-1000:]}"
            )
    return base_repo, worktree


def _cleanup_workspace(base_repo: Path, worktree: Path) -> None:
    if os.environ.get("MIRCA_FORMAL_IMAGE_WORKSPACE", "0") == "1":
        _formal_cleanup_workspace(str(worktree))
        return
    if base_repo == worktree:
        resolved = worktree.resolve()
        if resolved.parent != HOST_REPO_CACHE.resolve() or resolved.name.count("_") < 3:
            raise RuntimeError(f"refusing to remove unexpected workspace: {resolved}")
        shutil.rmtree(resolved, ignore_errors=True)
        return
    subprocess.run(
        [
            "git", "-C", str(base_repo), "worktree", "remove",
            "--force", "--force", str(worktree),
        ],
        capture_output=True,
        timeout=120,
    )
    subprocess.run(
        ["git", "-C", str(base_repo), "worktree", "prune", "--expire", "now"],
        capture_output=True,
        timeout=60,
    )


def _upsert_jsonl(path: Path, key: str, row: dict[str, Any]) -> None:
    """Atomically retain exactly one latest row per case.

    A failed case is a terminal experimental outcome too. Replacing by key
    prevents supervisor retries from inflating result counts while preserving
    the latest auditable record for every requested case.
    """
    ordered: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                existing = json.loads(line)
            except json.JSONDecodeError:
                continue
            value = str(existing.get(key) or "")
            if value:
                ordered[value] = existing
    value = str(row.get(key) or "")
    if not value:
        raise ValueError(f"row has no {key}: {row}")
    ordered[value] = row
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in ordered.values())
    )
    os.replace(temporary, path)


def _normalise_jsonl(path: Path, key: str) -> None:
    """Remove historical retry duplicates without changing latest outcomes."""
    if not path.is_file():
        return
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        value = str(row.get(key) or "")
        if value:
            rows[value] = row
    if not rows:
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows.values())
    )
    os.replace(temporary, path)


def _remove_jsonl_key(path: Path, key: str, value: str) -> None:
    if not path.is_file():
        return
    retained: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(row.get(key) or "") != value:
            retained.append(row)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in retained)
    )
    os.replace(temporary, path)


def _append_attempt(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _is_retryable_generation_error(error: str | None) -> bool:
    text = (error or "").lower()
    markers = (
        "badrequesterror", "json", "unterminated string",
        "expecting ',' delimiter", "connection", "timeout",
        "temporarily unavailable", "service unavailable",
    )
    return bool(text) and any(marker in text for marker in markers)


def _reset_workspace(worktree: Path, commit: str) -> None:
    subprocess.run(
        ["git", "-C", str(worktree), "reset", "--hard", commit],
        check=True,
        capture_output=True,
        timeout=180,
    )
    subprocess.run(
        ["git", "-C", str(worktree), "clean", "-fdx"],
        check=True,
        capture_output=True,
        timeout=180,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mini-parquet", type=Path)
    source.add_argument("--tasks-json", type=Path)
    parser.add_argument("--test-ids", type=Path, required=True)
    parser.add_argument(
        "--forbidden-test-ids",
        type=Path,
        default=None,
        help=(
            "All held-out IDs excluded during taxonomy induction. Defaults to all "
            "50 Mini rows for --mini-parquet; required with --tasks-json."
        ),
    )
    parser.add_argument("--benchmark", default="swebench_verified_mini")
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-provisional-taxonomy", action="store_true")
    parser.add_argument("--keep-worktree", action="store_true")
    parser.add_argument(
        "--infrastructure-retries",
        type=int,
        default=2,
        help="Retries after the first attempt for transport/JSON infrastructure errors.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    taxonomy = AdaptiveFailureTaxonomy.load(args.taxonomy)
    if taxonomy.status != "frozen" and not args.allow_provisional_taxonomy:
        parser.error(
            f"taxonomy status is {taxonomy.status!r}; pass --allow-provisional-taxonomy "
            "only for integration smoke tests"
        )

    if args.mini_parquet is not None:
        # Keep parquet-only dependencies out of module import so resume/IO
        # helpers and Lite JSON runs do not depend on the ambient pandas build.
        import pandas as pd

        frame = pd.read_parquet(args.mini_parquet)
        records = [dict(row) for row in frame.to_dict(orient="records")]
        source_ids = [str(row["instance_id"]) for row in records]
        if len(source_ids) != 50 or len(set(source_ids)) != 50:
            parser.error("Mini parquet must contain exactly 50 unique cases")
        forbidden_ids = (
            _read_ids(args.forbidden_test_ids)
            if args.forbidden_test_ids is not None
            else source_ids
        )
        dataset_source = str(args.mini_parquet.resolve())
    else:
        records = json.loads(args.tasks_json.read_text())
        if not isinstance(records, list):
            parser.error("--tasks-json must contain a JSON list")
        source_ids = [str(row["instance_id"]) for row in records]
        if args.forbidden_test_ids is None:
            parser.error("--forbidden-test-ids is required with --tasks-json")
        forbidden_ids = _read_ids(args.forbidden_test_ids)
        dataset_source = str(args.tasks_json.resolve())
    if len(forbidden_ids) != len(set(forbidden_ids)):
        parser.error("forbidden test manifest contains duplicate IDs")
    if taxonomy.forbidden_test_ids_sha256 != canonical_id_sha256(forbidden_ids):
        parser.error("taxonomy forbidden-test hash does not match held-out manifest")

    requested = _read_ids(args.test_ids)
    if not requested:
        parser.error("test ID manifest is empty")
    unknown = sorted(set(requested) - set(source_ids))
    if unknown:
        parser.error(f"test manifest contains IDs absent from task source: {unknown}")
    outside_holdout = sorted(set(requested) - set(forbidden_ids))
    if outside_holdout:
        parser.error(f"requested IDs are outside the held-out manifest: {outside_holdout}")
    leakage = sorted(set(requested) & set(taxonomy.source_task_ids))
    if leakage:
        parser.error(f"taxonomy training/test leakage: {leakage}")

    selected_ids = requested[args.start:]
    if args.limit is not None:
        selected_ids = selected_ids[: args.limit]
    by_id = {str(row["instance_id"]): row for row in records}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    predictions_path = args.output_dir / "predictions.jsonl"
    _normalise_jsonl(results_path, "task_id")
    _normalise_jsonl(predictions_path, "instance_id")
    completed_ids: set[str] = set()
    valid_result_ids: set[str] = set()
    if results_path.is_file():
        for line in results_path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("task_id") and not row.get("error"):
                valid_result_ids.add(str(row["task_id"]))
    if predictions_path.is_file():
        for line in predictions_path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            instance_id = str(row.get("instance_id") or "")
            if instance_id and not row.get("generation_error") and instance_id in valid_result_ids:
                completed_ids.add(instance_id)
    selected_ids = [task_id for task_id in selected_ids if task_id not in completed_ids]
    run_manifest = {
        "method": "adamast_inspired_simplified_monitor",
        "taxonomy_path": str(args.taxonomy.resolve()),
        "taxonomy_sha256": taxonomy.sha256,
        "taxonomy_status": taxonomy.status,
        "model": config["llm"]["act_agent"].get("model", ""),
        "act_max_iterations": int(
            config["llm"]["act_agent"].get("act_max_iterations", 500)
        ),
        "dataset_source": dataset_source,
        "forbidden_test_ids_sha256": canonical_id_sha256(forbidden_ids),
        "test_ids": requested,
        "test_ids_sha256": canonical_id_sha256(requested),
        "resumed_completed_ids": sorted(completed_ids),
        "runtime_extra_llm_calls_per_checkpoint": 0,
        "failed_case_policy": (
            "one semantic generation attempt; bounded retries only for repository, "
            "transport, or malformed-tool-JSON infrastructure failures; invalid "
            "predictions are blocked from official evaluation"
        ),
        "official_evaluation": (
            "predictions.jsonl must be evaluated by the standard SWE-bench Docker evaluator; "
            "runner.success is only a host F2P/PTP smoke signal"
        ),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n"
    )

    unresolved_infrastructure: list[str] = []
    attempts_path = args.output_dir / "attempts.audit.jsonl"
    for ordinal, task_id in enumerate(selected_ids, start=1):
        task = by_id[task_id]
        started = time.time()
        base_repo: Path | None = None
        worktree: Path | None = None
        try:
            base_repo, worktree = _prepare_workspace(task)
            # Isolate this comparison arm from MIRCA skills/MI.  ActAgent's
            # legacy default is skills_evolution.enabled=True when the key is
            # absent, so this must be explicit rather than relying on config.
            act_config = dict(config["llm"]["act_agent"])
            act_config["skills_evolution"] = {
                "enabled": False,
                "use_mi_doclib": False,
            }
            # The shared base environment contains editable installs from old
            # SWE-bench worktrees.  Put this fresh worktree first for every
            # subprocess spawned by the agent and the host smoke evaluator.
            previous_pythonpath = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = str(worktree)
            try:
                result = None
                for attempt in range(1, args.infrastructure_retries + 2):
                    monitor = AdaptiveFailureRuntimeMonitor(taxonomy)
                    runner = DualAgentRunner(DualAgentConfig(
                        act_config=act_config,
                        critical_config=act_config,
                        max_interventions=0,
                        dry_run=True,
                        skill_step_injector=None,
                    ))
                    result = runner.run(
                        task_id=task_id,
                        task_description=str(task.get("problem_statement", "")),
                        workspace=str(worktree),
                        benchmark=args.benchmark,
                        split="test",
                        task_fail_to_pass=_parse_test_list(task.get("FAIL_TO_PASS")),
                        task_test_patch=str(task.get("test_patch") or ""),
                        task_pass_to_pass=_parse_test_list(task.get("PASS_TO_PASS")),
                        runtime_monitor=monitor,
                    )
                    _append_attempt(attempts_path, {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "task_id": task_id,
                        "attempt": attempt,
                        "error": result.error,
                        "total_steps": result.total_steps,
                    })
                    if not _is_retryable_generation_error(result.error):
                        break
                    if attempt <= args.infrastructure_retries:
                        print(
                            f"[{task_id}] retryable generation infrastructure error; "
                            f"retry {attempt}/{args.infrastructure_retries}",
                            flush=True,
                        )
                        _reset_workspace(worktree, str(task["base_commit"]))
                assert result is not None
                if result.error:
                    raise RuntimeError(result.error)
            finally:
                if previous_pythonpath is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = previous_pythonpath
            record = {
                "task_id": task_id,
                "method": "adamast_inspired_simplified_monitor",
                "host_test_success": result.success,
                "official_status": "pending_docker_evaluation",
                "total_steps": result.total_steps,
                "final_patch_nonempty": bool(result.final_patch.strip()),
                "trajectory_path": result.trajectory_path,
                "error": result.error,
                "elapsed_s": round(time.time() - started, 1),
                "runtime_monitor": result.runtime_monitor,
                "protocol_valid": bool(
                    result.runtime_monitor.get("all_required_fired") and not result.error
                ),
            }
            _upsert_jsonl(results_path, "task_id", record)
            _upsert_jsonl(predictions_path, "instance_id", {
                "instance_id": task_id,
                "model_name_or_path": (
                    f"{act_config.get('model', '')}+adamast-inspired-monitor+"
                    f"{taxonomy.sha256[:12]}"
                ),
                "model_patch": result.final_patch,
            })
            print(
                f"[{ordinal}/{len(selected_ids)}] {task_id} "
                f"patch={bool(result.final_patch.strip())} "
                f"checkpoints={len(result.runtime_monitor.get('checkpoints', []))} "
                f"host_success={result.success}",
                flush=True,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            _upsert_jsonl(results_path, "task_id", {
                "task_id": task_id,
                "method": "adamast_inspired_simplified_monitor",
                "host_test_success": False,
                "official_status": "blocked_infrastructure_retry_required",
                "final_patch_nonempty": False,
                "error": error_text,
                "elapsed_s": round(time.time() - started, 1),
                "protocol_valid": False,
                "attempt_policy": "semantic_attempt_not_counted_due_to_infrastructure",
            })
            _remove_jsonl_key(predictions_path, "instance_id", task_id)
            unresolved_infrastructure.append(task_id)
            print(f"[{ordinal}/{len(selected_ids)}] {task_id} ERROR: {exc}", flush=True)
        finally:
            if base_repo is not None and worktree is not None and not args.keep_worktree:
                _cleanup_workspace(base_repo, worktree)
    if unresolved_infrastructure:
        print(
            "Infrastructure-invalid cases remain: "
            + ", ".join(unresolved_infrastructure),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
