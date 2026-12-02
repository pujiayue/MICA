#!/usr/bin/env python3
"""Fail-closed checks shared by formal MICA experiment launchers."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import urllib.request

import yaml


AUDITED_PREWARMED_DAEMONS = {
    value.strip()
    for value in os.environ.get("MICA_AUDITED_DOCKER_HOSTS", "").split(",")
    if value.strip()
}
DAEMON_AUDIT_MANIFEST = pathlib.Path(
    os.environ.get(
        "MICA_DAEMON_AUDIT_MANIFEST",
        "artifacts/runtime/audited_daemons.json",
    )
)
NO_FEEDBACK_METHODS = {"act_only"}
FEEDBACK_RECOVERY_METHODS = {
    "agentracer", "agenttracer_v2", "llm_judge", "llm_as_judge",
    "adamast", "adamast_inspired", "adamast_inspired_recovery",
    "formal_l1", "old_l1",
    "l1_agenttracer", "l1_llmjudge",
    "l2_agenttracer", "l2_llmjudge",
    "l3_agenttracer", "l3_llmjudge",
    "analysis_direct_feedback_rewind",
    "analysis_mi_feedback_rewind",
    "analysis_memory_feedback_rewind",
}
ONLINE_INTERVENTION_METHODS = {
    "l2_agenttracer", "l2_llmjudge", "l3_agenttracer", "l3_llmjudge"
}
OLD_ONLINE_INTERVENTION_METHODS = {"formal_l2", "old_l2"}
PRE_CASE_METHODS = {"formal_l3", "old_l3"}
NEW_LOCALIZED_METHODS = {
    "l1_agenttracer", "l1_llmjudge",
    "l2_agenttracer", "l2_llmjudge",
    "l3_agenttracer", "l3_llmjudge",
}
NEW_ONLINE_METHODS = {
    "l2_agenttracer", "l2_llmjudge", "l3_agenttracer", "l3_llmjudge"
}
RETIRED_AMBIGUOUS_METHODS = {"mica_l1", "mica_l2", "mica_l3"}
MIN_OUTPUT_FREE_BYTES = int(os.environ.get("MICA_MIN_OUTPUT_FREE_GIB", "10")) * 1024**3
MAX_IO_FULL_AVG10 = 20.0


def load_endpoint(config_path: pathlib.Path) -> tuple[str, str]:
    payload = yaml.safe_load(config_path.read_text())
    if "base_url" in payload:
        return str(payload["base_url"]), str(payload.get("api_key", "token-mica"))
    act = payload.get("llm", {}).get("act_agent", {})
    return str(act["base_url"]), str(act.get("api_key", "token-mica"))


def load_ids(path: pathlib.Path) -> list[str]:
    text = path.read_text()
    if path.suffix == ".json":
        value = json.loads(text)
        if not isinstance(value, list):
            raise ValueError("JSON select must be a list")
        return [str(item) for item in value]
    return [line.strip() for line in text.splitlines() if line.strip()]


def orphaned_rewind_tests() -> list[str]:
    """Return only unmistakable abandoned SWE rewind test processes.

    A live evaluator owns its descendants.  A `tests/runtests.py` process with
    PPID 1 and a deleted SWE worktree cannot report a result, but can retain
    deleted files and saturate the shared disk.  Do not classify ordinary test
    processes as orphans.
    """
    result: list[str] = []
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            status = proc.joinpath("status").read_text(errors="replace")
            ppid = next(
                line.split()[1] for line in status.splitlines() if line.startswith("PPid:")
            )
            cmdline = proc.joinpath("cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            cwd = os.readlink(proc / "cwd")
        except (FileNotFoundError, OSError, StopIteration):
            continue
        if (
            ppid == "1"
            and "python tests/runtests.py" in cmdline
            and "swebench_repos" in cwd
            and "(deleted)" in cwd
        ):
            result.append(proc.name)
    return result


def io_full_avg10() -> float | None:
    try:
        for line in pathlib.Path("/proc/pressure/io").read_text().splitlines():
            if line.startswith("full "):
                for token in line.split():
                    if token.startswith("avg10="):
                        return float(token.split("=", 1)[1])
    except OSError:
        return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--allow-feedback-rewind", action="store_true")
    ap.add_argument("--gate-calibration")
    ap.add_argument("--knowledge-manifest")
    args = ap.parse_args()

    errors: list[str] = []
    config = pathlib.Path(args.config).resolve()
    select = pathlib.Path(args.select).resolve()
    output = pathlib.Path(args.output_root).resolve()

    docker_host = os.environ.get("DOCKER_HOST")
    if not AUDITED_PREWARMED_DAEMONS:
        errors.append("MICA_AUDITED_DOCKER_HOSTS is empty")
    if docker_host not in AUDITED_PREWARMED_DAEMONS:
        errors.append(
            "Docker must be an audited prewarmed daemon: "
            f"{docker_host}; allowed={sorted(AUDITED_PREWARMED_DAEMONS)}"
        )
    try:
        daemon_audit = json.loads(DAEMON_AUDIT_MANIFEST.read_text())
        audited_hosts = {
            str(row.get("docker_host"))
            for row in daemon_audit.get("daemons", [])
            if isinstance(row, dict)
        }
        policy = daemon_audit.get("policy", {})
        if docker_host not in audited_hosts:
            errors.append(f"Docker host absent from daemon audit manifest: {docker_host}")
        if policy.get("registry_pull") is not False or policy.get("runtime_build") is not False:
            errors.append("daemon audit manifest does not enforce no-pull/no-build")
    except Exception as exc:
        errors.append(f"invalid daemon audit manifest {DAEMON_AUDIT_MANIFEST}: {exc}")
    try:
        subprocess.run(["docker", "info"], check=True, timeout=10,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        errors.append(f"prewarmed Docker unavailable: {exc}")

    try:
        base_url, api_key = load_endpoint(config)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with opener.open(request, timeout=10) as response:
            models = json.loads(response.read())
        if not models.get("data"):
            errors.append("model endpoint returned no models")
    except Exception as exc:
        errors.append(f"model endpoint unhealthy: {exc}")

    try:
        ids = load_ids(select)
        if not ids or len(ids) != len(set(ids)):
            errors.append(f"select is empty or contains duplicates: {len(ids)} rows")
    except Exception as exc:
        ids = []
        errors.append(f"invalid select: {exc}")

    method = args.method.lower().replace("-", "_")
    if method in RETIRED_AMBIGUOUS_METHODS:
        errors.append(
            f"{method} is a retired ambiguous ID; use old_L* or an explicit "
            "L*-AgentTracer/L*-LLMJudge ID"
        )
    if method in NO_FEEDBACK_METHODS and args.allow_feedback_rewind:
        errors.append(f"{method} must not receive feedback or rewind")
    if method in FEEDBACK_RECOVERY_METHODS and not args.allow_feedback_rewind:
        errors.append(
            f"{method} is a feedback-recovery arm and must declare "
            "--allow-feedback-rewind"
        )
    if method in OLD_ONLINE_INTERVENTION_METHODS and not args.allow_feedback_rewind:
        errors.append("old_L2 must explicitly allow its historical same-step correction")
    if method in ONLINE_INTERVENTION_METHODS and not args.allow_feedback_rewind:
        errors.append(f"{method} must explicitly allow transactional feedback redo")
    if method in PRE_CASE_METHODS and args.allow_feedback_rewind:
        errors.append("old_L3 is pre-case injection only and must not enable rewind")

    if method in NEW_ONLINE_METHODS:
        if not args.gate_calibration:
            errors.append(f"{method} requires --gate-calibration from train/dev")
        elif not pathlib.Path(args.gate_calibration).is_file():
            errors.append(f"gate calibration does not exist: {args.gate_calibration}")
        if not args.knowledge_manifest:
            errors.append(f"{method} requires --knowledge-manifest for K_L1_new")
        else:
            try:
                knowledge = json.loads(pathlib.Path(args.knowledge_manifest).read_text())
                if knowledge.get("knowledge_id") != "K_L1_new":
                    errors.append("new L2/L3 must read knowledge_id=K_L1_new")
                if knowledge.get("frozen") is not True:
                    errors.append("K_L1_new manifest must be frozen")
                if int(knowledge.get("official_resolved_source_count") or 0) < 1:
                    errors.append("K_L1_new has no externally validated recovery")
                if int(knowledge.get("experience_count") or 0) < 1:
                    errors.append("K_L1_new contains no experience")
                if knowledge.get("source_method") not in {
                    "L1-AgentTracer", "L1-LLMJudge", "L1-new-combined"
                }:
                    errors.append("K_L1_new source must be a new L1 variant")
                if int(knowledge.get("test_trajectory_count", -1)) != 0:
                    errors.append("K_L1_new must contain no test trajectories")
            except Exception as exc:
                errors.append(f"invalid K_L1_new manifest: {exc}")

    faiss_backend = None
    faiss_embedding_backend = None
    if method in NEW_LOCALIZED_METHODS | {"formal_l1", "old_l1"}:
        try:
            project_root = pathlib.Path(__file__).resolve().parents[1]
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from mica.skills.embedding_service import FAISSIndex, make_embedding_service

            faiss_probe = FAISSIndex(make_embedding_service(mock=False))
            faiss_probe.build(["diagnostic-a", "diagnostic-b", "diagnostic-c"])
            faiss_probe.search("diagnostic-a", top_k=3)
            faiss_backend = faiss_probe.backend
            faiss_embedding_backend = faiss_probe.embedding_backend
            if "faiss_indexflatip" not in faiss_backend:
                errors.append(
                    f"{method} requires an actual FAISS IndexFlatIP backend: {faiss_backend}"
                )
            if not faiss_embedding_backend.startswith(
                "deterministic_hashing_word_char_ngram:4096"
            ):
                errors.append(
                    f"{method} frozen protocol requires deterministic 4096-d hashing "
                    f"embeddings: {faiss_embedding_backend}"
                )
        except Exception as exc:
            errors.append(f"{method} FAISS runtime unavailable: {exc}")
            faiss_embedding_backend = None

    try:
        gpu_rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        memory = {int(row.split(",")[0]): int(row.split(",")[1]) for row in gpu_rows}
        for gpu in (int(value) for value in args.gpus.split(",")):
            if memory.get(gpu, 0) < 10_000:
                errors.append(f"GPU{gpu} has no loaded model ({memory.get(gpu, 0)} MiB)")
    except Exception as exc:
        errors.append(f"GPU inspection failed: {exc}")

    output.parent.mkdir(parents=True, exist_ok=True)
    free = os.statvfs(output.parent).f_bavail * os.statvfs(output.parent).f_frsize
    if free < MIN_OUTPUT_FREE_BYTES:
        errors.append(
            f"less than {MIN_OUTPUT_FREE_BYTES // 1024**3} GiB free at {output.parent}"
        )

    # New model work must not enter a host already in a filesystem full-stall.
    # In that condition vLLM health endpoints can remain bound while every
    # experiment waits in jbd2_log_wait_for_space and GPUs misleadingly show 0%.
    pressure = io_full_avg10()
    if pressure is not None and pressure > MAX_IO_FULL_AVG10:
        errors.append(
            f"host I/O full-stall avg10={pressure:.2f} exceeds {MAX_IO_FULL_AVG10:.2f}; "
            "pause evaluators and recover disk before launching GPU work"
        )
    storage_checks: list[tuple[pathlib.Path, int]] = []
    for item in (
        value.strip()
        for value in os.environ.get("MICA_STORAGE_MIN_FREE", "").split(",")
        if value.strip()
    ):
        try:
            mount_text, minimum_gib = item.rsplit(":", 1)
            storage_checks.append((pathlib.Path(mount_text), int(minimum_gib) * 1024**3))
        except ValueError:
            errors.append(
                "MICA_STORAGE_MIN_FREE must use /mount:minimum_gib entries"
            )
    for mount, minimum in storage_checks:
        try:
            mount_free = os.statvfs(mount).f_bavail * os.statvfs(mount).f_frsize
        except OSError as exc:
            errors.append(f"cannot inspect {mount}: {exc}")
            continue
        if mount_free < minimum:
            errors.append(
                f"less than {minimum // 1024**3} GiB free at {mount}: {mount_free} bytes"
            )
    abandoned_tests = orphaned_rewind_tests()
    if abandoned_tests:
        errors.append(
            "orphaned deleted-worktree SWE test processes present: "
            + ",".join(abandoned_tests[:20])
        )

    duplicate_writers = []
    for cmdline_path in pathlib.Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = [
                value.decode(errors="replace")
                for value in cmdline_path.read_bytes().split(b"\0")
                if value
            ]
        except (OSError, PermissionError):
            continue
        if "benchmarks.swebench.run_infer" not in argv:
            continue
        try:
            writer_output = pathlib.Path(argv[argv.index("--output-dir") + 1]).resolve()
        except (ValueError, IndexError):
            continue
        if writer_output == output:
            duplicate_writers.append(cmdline_path.parent.name)
    if duplicate_writers:
        errors.append("active generation writer already owns output: " + ",".join(duplicate_writers))

    project_root = pathlib.Path(__file__).resolve().parents[1]
    policy_sources = [project_root / "mica/act_agent/act_agent.py"]
    benchmark_root = os.environ.get("MICA_OPENHANDS_BENCH_ROOT", "")
    if benchmark_root:
        policy_sources.append(
            pathlib.Path(benchmark_root) / "benchmarks/swebench/run_infer.py"
        )
    for policy_source in policy_sources:
        if not policy_source.is_file():
            errors.append(f"offline policy source missing: {policy_source}")
            continue
        if "SWE_BENCH_OFFLINE_POLICY" not in policy_source.read_text(errors="replace"):
            errors.append(f"SWE offline policy missing from {policy_source}")
    if benchmark_root:
        docker_guard_source = pathlib.Path(benchmark_root) / "sitecustomize.py"
        if not docker_guard_source.is_file() or (
            "MICA_OFFLINE_DOCKER_PULL_BLOCKED"
            not in docker_guard_source.read_text(errors="replace")
        ):
            errors.append(f"offline Docker pull guard missing from {docker_guard_source}")

    report = {
        "ok": not errors,
        "config": str(config),
        "select": str(select),
        "select_count": len(ids),
        "output_root": str(output),
        "method": method,
        "gpus": args.gpus,
        "gate_calibration": args.gate_calibration,
        "knowledge_manifest": args.knowledge_manifest,
        "docker_host": os.environ.get("DOCKER_HOST"),
        "daemon_audit_manifest": str(DAEMON_AUDIT_MANIFEST),
        "io_full_avg10": pressure,
        "faiss_backend": faiss_backend,
        "faiss_embedding_backend": faiss_embedding_backend,
        "orphaned_rewind_test_count": len(abandoned_tests),
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0 if not errors else 30


if __name__ == "__main__":
    raise SystemExit(main())
