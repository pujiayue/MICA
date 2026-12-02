#!/usr/bin/env python3
"""Durable GPTOSS -> Qwen new-MICA experiment state machine for Yingboyun."""

from __future__ import annotations

import json
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path("/root/MICA/code_ready")
PAIR = Path("/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915")
GBASE = Path("/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917")
QBASE = Path("/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916")
GCMP = Path("/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b")
QCMP = Path("/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b")
GTRAIN = Path("/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite")
QTRAIN = Path("/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b/swe_lite")
PY = "/root/data/mica_runtime/venvs/mica-root/bin/python"
SYS = "/usr/bin/python3"
ALL150 = GCMP / "frozen/test150.txt"
QALL150 = CODE / "data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt"
GUNRES = GCMP / "frozen/test_unresolved.json"
QUNRES = QCMP / "frozen/test_unresolved.json"
STATUS = GBASE / "two_model_sequence.status"
LOG = GBASE / "two_model_sequence.log"
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def note(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}\n")


def pid_alive(path: Path) -> bool:
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return False
        return True
    except (OSError, ValueError):
        return False


def spawn(
    pid_file: Path,
    log_file: Path,
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    guards: tuple[Path, ...] = (),
) -> None:
    if pid_alive(pid_file) or any(pid_alive(path) for path in guards):
        return
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    handle = log_file.open("ab")
    process = subprocess.Popen(
        command,
        cwd=CODE,
        stdin=subprocess.DEVNULL,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=merged,
    )
    handle.close()
    pid_file.write_text(f"{process.pid}\n")
    note(f"started pid={process.pid} command={' '.join(command)}")


def call(command: list[str], log_file: Path | None = None) -> bool:
    if log_file is None:
        result = subprocess.run(command, cwd=CODE, check=False)
    else:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("ab") as handle:
            result = subprocess.run(
                command, cwd=CODE, stdout=handle, stderr=subprocess.STDOUT, check=False
            )
    return result.returncode == 0


def ids(path: Path) -> list[str]:
    try:
        value = json.loads(path.read_text())
        return [str(item) for item in value]
    except json.JSONDecodeError:
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def latest(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("task_id"):
            rows[str(row["task_id"])] = row
    return rows


def trajectory_patch(path: Path) -> str:
    patch = ""
    if not path.is_file():
        return patch
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("record_type") == "finish":
            patch = str(row.get("final_patch") or "")
    return patch


def valid_rewind(row: dict) -> bool:
    if row.get("ca_analysis_failed"):
        return False
    if str(row.get("final_failure_reason") or "").lower() in {
        "infrastructure", "empty_patch_retry_required",
    }:
        return False
    if row.get("localization_result") and not row.get("localization_immutable_digest"):
        return False
    for round_row in reversed(row.get("rounds") or []):
        path = Path(str(round_row.get("new_trajectory_path") or ""))
        if trajectory_patch(path).strip():
            return True
    return False


def rewind_count(task_file: Path, ledger: Path) -> int:
    rows = latest(ledger)
    return sum(valid_rewind(rows.get(task, {})) for task in ids(task_file))


def combined_rewind_count(task_file: Path, ledgers: list[Path]) -> int:
    sources = [latest(path) for path in ledgers]
    return sum(
        any(valid_rewind(source.get(task, {})) for source in sources)
        for task in ids(task_file)
    )


def task_ledger_complete(task_file: Path, ledger: Path) -> bool:
    """Return whether every frozen shard task has a durable terminal row.

    Completion here is intentionally independent of repair success: an
    unresolved terminal result is still a completed experimental case and
    must not be relaunched once per supervisor tick.
    """
    expected = ids(task_file)
    completed = latest(ledger)
    return bool(expected) and all(task_id in completed for task_id in expected)


def qwen_agentracer_tail_tasks() -> dict[str, list[str]]:
    marker = QBASE / "new_l1_tasks/agentracer_tail_split.json"
    if not marker.is_file():
        return {}
    value = json.loads(marker.read_text())
    lanes = {
        lane: [str(task_id) for task_id in value.get(lane, [])]
        for lane in ("tail0", "tail1")
    }
    flat = lanes["tail0"] + lanes["tail1"]
    if not all(lanes.values()) or len(flat) != len(set(flat)):
        raise RuntimeError("invalid or overlapping Qwen AgentTracer tail split")
    if set(flat) != set(str(x) for x in value.get("pending_snapshot", [])):
        raise RuntimeError("Qwen AgentTracer tail split changed from frozen snapshot")
    return lanes


def qwen_l1_source_ledgers(backend: str) -> list[Path]:
    paths = [
        QBASE / f"new_l1_{backend}/lanes/lane0/generation/results.jsonl",
        QBASE / f"new_l1_{backend}/lanes/lane1/generation/results.jsonl",
    ]
    if backend == "agentracer" and qwen_agentracer_tail_tasks():
        paths.extend(
            QBASE / f"new_l1_agentracer/lanes/{lane}/generation/results.jsonl"
            for lane in ("tail0", "tail1")
        )
    return paths


def l2_count(path: Path) -> int:
    return sum(
        row.get("generation_complete") is True
        and (
            bool(str(row.get("final_patch") or "").strip())
            or row.get("terminal_unresolved") is True
        )
        for row in latest(path).values()
    )


def prediction_ready(
    path: Path, expected: int, allowed_empty: set[str] | None = None
) -> bool:
    if not path.is_file():
        return False
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            return False
    empty_ids = {
        str(row.get("instance_id"))
        for row in rows
        if not str(row.get("model_patch") or "").strip()
    }
    return (
        len(rows) == expected
        and len({row.get("instance_id") for row in rows}) == expected
        and empty_ids == (allowed_empty or set())
    )


def gpu_snapshot() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    return ";".join(line.strip() for line in result.stdout.splitlines())


def set_status(phase: str, message: str) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_name(f".{STATUS.name}.tmp.{os.getpid()}")
    temporary.write_text(
        f"updated_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        f"state=running\nphase={phase}\nnote={message}\n"
        f"gpu_index_mem_mib_util_pct={gpu_snapshot()}\n"
    )
    os.replace(temporary, STATUS)


def export_rewind(
    results: Path,
    task_file: Path,
    output: Path,
    model: str,
    *,
    require_nonempty: bool = True,
) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    return call(
        [
            SYS, "-S", str(CODE / "scripts/export_latest_rewind_predictions.py"),
            "--results", str(results), "--task-ids", str(task_file),
            "--output", str(output), "--manifest", str(output.parent / "provenance.jsonl"),
            "--model-name", model,
        ] + (["--require-nonempty-patches"] if require_nonempty else []),
        output.parent / "export.log",
    )


def start_eval(select: Path, pred_root: Path, output: Path, models: list[str]) -> None:
    if (output / "OFFICIAL_COMPLETE").is_file():
        return
    spawn(
        output / "queue.pid",
        output / "queue.log",
        ["bash", str(CODE / "scripts/supervise_mica_official_eval_group.sh")],
        env={
            "SELECT": str(select),
            "PREDICTIONS_ROOT": str(pred_root),
            "OUTPUT_ROOT": str(output),
            "MODELS": ",".join(models),
        },
        guards=(output / "supervisor.pid",),
    )


def ensure_gpt_l1() -> tuple[Path, Path]:
    attempt = PAIR / "l1_agentracer_empty_patch_retry/attempt1"
    agent_results = attempt / "merged/generation/results.jsonl"
    judge_results = PAIR / "l1_llmjudge_merged/generation/results.jsonl"
    if not agent_results.is_file() or not judge_results.is_file():
        for lane in (0, 1):
            if not agent_results.is_file():
                spawn(
                    attempt / f"lane{lane}/queue.pid",
                    attempt / f"lane{lane}/queue.log",
                    ["bash", str(CODE / "scripts/launch_gptoss20b_l1_agentracer_empty_retry_shard.sh"), str(lane)],
                    guards=(attempt / f"lane{lane}/launcher.pid",),
                )
            if not judge_results.is_file():
                spawn(
                    PAIR / f"l1_llmjudge_shards/lane{lane}/queue.pid",
                    PAIR / f"l1_llmjudge_shards/lane{lane}/queue.log",
                    ["bash", str(CODE / "scripts/launch_gptoss20b_l1_llmjudge_shard.sh"), str(lane)],
                    guards=(PAIR / f"l1_llmjudge_shards/lane{lane}/launcher.pid",),
                )
    if not agent_results.is_file():
        spawn(
            attempt / "queue-supervisor.pid",
            attempt / "queue-supervisor.log",
            ["bash", str(CODE / "scripts/supervise_gptoss20b_l1_agentracer_empty_retry.sh")],
            guards=(attempt / "supervisor.pid",),
        )
    if not judge_results.is_file():
        spawn(
            PAIR / "l1_llmjudge_merged/queue-supervisor.pid",
            PAIR / "l1_llmjudge_merged/queue-supervisor.log",
            ["bash", str(CODE / "scripts/supervise_gptoss20b_l1_llmjudge_merge.sh")],
            guards=(PAIR / "l1_llmjudge_merged/merge_supervisor.pid",),
        )
    if not agent_results.is_file():
        call(
            [SYS, "-S", str(CODE / "scripts/merge_gptoss20b_l1_agentracer_empty_retry.py")],
            attempt / "queue-merge-attempt.log",
        )
    if not judge_results.is_file():
        call(
            [SYS, "-S", str(CODE / "scripts/merge_gptoss20b_l1_llmjudge_shards.py")],
            PAIR / "l1_llmjudge_merged/queue-merge-attempt.log",
        )
    return agent_results, judge_results


def stage_l2_predictions(
    base: Path, eval_root: Path, model_agent: str, model_judge: str
) -> tuple[Path, Path]:
    pred_root = eval_root / "predictions"
    pairs = (
        ("new_l2_agentracer", model_agent),
        ("new_l2_llm_judge", model_judge),
    )
    for arm, model in pairs:
        source = base / arm / "generation/predictions.jsonl"
        target = pred_root / model / "predictions.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return pred_root, eval_root / "evaluation"


def prepare_l3(
    *,
    base: Path,
    model_id: str,
    all_test: Path,
    l2_eval: Path,
    l2_models: dict[str, str],
    allow_partial: bool = False,
) -> bool:
    ready = True
    for backend, method in (
        ("agentracer", "L3-AgentTracer"),
        ("llmjudge", "L3-LLMJudge"),
    ):
        l2_arm = "new_l2_agentracer" if backend == "agentracer" else "new_l2_llm_judge"
        output = base / f"new_l3_{backend}/fallback_input"
        identity_path = output / "METHOD_IDENTITY.json"
        identity = json.loads(identity_path.read_text()) if identity_path.is_file() else {}
        if identity and identity.get("input_selection_complete", True):
            continue
        # Each running launcher owns an immutable task snapshot. Extend the
        # cumulative snapshot only between batches; completed cases are resumed.
        root = output.parent / "fallback"
        if pid_alive(root / "queue.pid") or pid_alive(root / "launcher.pid"):
            ready = False
            continue
        ok = call(
            [
                PY, str(CODE / "scripts/prepare_new_l3_fallback.py"),
                "--method", method, "--model-id", model_id, "--all-test", str(all_test),
                "--l2-results", str(base / l2_arm / "generation/results.jsonl"),
                "--l2-status-dir", str(l2_eval / "models" / l2_models[backend] / "status"),
                "--calibration", str(base / "new_l2_calibration/frozen_multisignal_gate.json"),
                "--knowledge-library", str(base / "new_l2_knowledge/reused_mi_skills_inventory.json"),
                "--knowledge-manifest", str(base / "new_l2_knowledge/reused_mi_skills_manifest.json"),
                "--output-dir", str(output),
            ] + (["--allow-partial"] if allow_partial else []),
            output.parent / "prepare.log",
        )
        ready = ready and ok
    return ready


def start_l3(base: Path, model_token: str) -> bool:
    raise RuntimeError("L2+terminal-L1 is not L3; user restored pre-case-only L3 on 2026-09-17")
    all_done = True
    for backend in ("agentracer", "llmjudge"):
        root = base / f"new_l3_{backend}"
        tasks = root / "fallback_input/fallback_tasks.json"
        if not tasks.is_file():
            all_done = False
            continue
        expected = len(ids(tasks))
        result = root / "fallback/generation/results.jsonl"
        if rewind_count(tasks, result) < expected:
            all_done = False
            spawn(
                root / "fallback/queue.pid",
                root / "fallback/queue.log",
                ["bash", str(CODE / "scripts/launch_new_l3_fallback_arm.sh"), model_token, backend],
                guards=(root / "fallback/launcher.pid",),
            )
    return all_done


def compose_l3(
    *,
    base: Path,
    all_test: Path,
    l2_eval: Path,
    l2_models: dict[str, str],
    l3_models: dict[str, str],
) -> tuple[Path, Path]:
    pred_root = base / "new_l3_official_eval/predictions"
    for backend in ("agentracer", "llmjudge"):
        root = base / f"new_l3_{backend}"
        task_file = root / "fallback_input/fallback_tasks.json"
        fallback = root / "fallback/predictions.jsonl"
        if not export_rewind(
            root / "fallback/generation/results.jsonl",
            task_file, fallback, f"{l3_models[backend]}-fallback",
        ):
            raise RuntimeError(f"failed to export {backend} L3 fallback")
        l2_arm = "new_l2_agentracer" if backend == "agentracer" else "new_l2_llm_judge"
        output = pred_root / l3_models[backend] / "predictions.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not call(
            [
                SYS, "-S", str(CODE / "scripts/compose_new_l3_predictions.py"),
                "--all-test", str(all_test),
                "--l2-predictions", str(base / l2_arm / "generation/predictions.jsonl"),
                "--l2-status-dir", str(l2_eval / "models" / l2_models[backend] / "status"),
                "--fallback-predictions", str(fallback),
                "--model-name", l3_models[backend], "--output", str(output),
                "--manifest", str(output.parent / "COMPOSITION_MANIFEST.json"),
            ],
            output.parent / "compose.log",
        ):
            raise RuntimeError(f"failed to compose {backend} L3")
    return pred_root, base / "new_l3_official_eval/evaluation"


def stop_gpt_services() -> bool:
    pid_file = GBASE / "runtime_stack/supervisor.pid"
    if not pid_alive(pid_file):
        return True
    pid = int(pid_file.read_text())
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    if "supervise_yingboyun_gptoss_services.sh" not in command:
        raise RuntimeError(f"refusing to stop unexpected GPT supervisor pid={pid}")
    os.kill(pid, signal.SIGTERM)
    note(f"requested GPT service supervisor stop pid={pid}")
    return False


def qwen_ready() -> bool:
    for url in ("http://127.0.0.1:8000/health", "http://127.0.0.1:8011/health",
                "http://127.0.0.1:8012/health", "http://127.0.0.1:8020/health"):
        if subprocess.run(
            ["curl", "--noproxy", "*", "-fsS", "--max-time", "5", url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode:
            return False
    return True


def service_ports_ready() -> bool:
    for port in (8000, 8011, 8012):
        if subprocess.run(
            ["curl", "--noproxy", "*", "-fsS", "--max-time", "5",
             f"http://127.0.0.1:{port}/health"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode:
            return False
    return True


def is_test_process_command(command: str) -> bool:
    """Recognize a real pytest/Django test process from ``ps`` arguments."""
    argv = command.split()
    executable = Path(argv[0]).name if argv else ""
    python_test_module = (
        executable.startswith("python")
        and "-m" in argv
        and any(arg in {"pytest", "py.test"} for arg in argv)
    )
    django_test_runner = (
        executable.startswith("python")
        and any(Path(arg).name == "runtests.py" for arg in argv[1:])
    )
    return (
        executable in {"pytest", "py.test"}
        or python_test_module
        or django_test_runner
    )


def terminate_overlong_managed_tests(max_seconds: int = 900) -> None:
    """Release workers from shell timeouts that failed to reap pytest.

    Only pytest descendants of current MICA GPU workers are eligible.  A
    detached orphan is eligible only when its cwd is an experiment OCI
    worktree and it has outlived the normal guard by at least one hour.
    """
    worker_pid_files = [
        GBASE / "new_l2_agentracer/worker.pid",
        GBASE / "new_l2_llm_judge/worker.pid",
        QBASE / "new_l2_agentracer/worker.pid",
        QBASE / "new_l2_llm_judge/worker.pid",
    ]
    for base in (GBASE, QBASE):
        for backend in ("agentracer", "llmjudge"):
            worker_pid_files.append(
                base / f"new_l3_{backend}/fallback/launcher.pid"
            )
    # New-L1 workers execute repository tests through an interactive shell.
    # Track their owned launcher roots as well so a test process that ignores
    # the agent's normal tool timeout can be terminated without recycling the
    # whole durable shard.
    for backend in ("agentracer", "llmjudge"):
        for lane in (0, 1):
            worker_pid_files.append(
                QBASE / f"new_l1_{backend}/lanes/lane{lane}/launcher.pid"
            )
    for lane in ("tail0", "tail1"):
        worker_pid_files.append(
            QBASE / f"new_l1_agentracer/lanes/{lane}/launcher.pid"
        )
    repaired = GBASE / "l2_repaired_after_l3_20260917"
    for backend in ("new_l2_agentracer", "new_l2_llm_judge"):
        for lane in (0, 1):
            worker_pid_files.append(
                repaired / backend / "lanes" / f"lane{lane}" / "worker.pid"
            )
    roots = {
        int(path.read_text().strip())
        for path in worker_pid_files
        if pid_alive(path)
    }
    result = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,pgid=,etimes=,args="],
        text=True, stdout=subprocess.PIPE, check=False,
    )
    rows: dict[int, tuple[int, int, int, str]] = {}
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 4)
        if len(fields) == 5:
            rows[int(fields[0])] = (
                int(fields[1]), int(fields[2]), int(fields[3]), fields[4]
            )

    def managed_descendant(pid: int) -> bool:
        current = pid
        for _ in range(64):
            if current in roots:
                return True
            row = rows.get(current)
            if row is None or row[0] <= 1:
                return False
            current = row[0]
        return False

    for pid, (ppid, pgid, elapsed, command) in rows.items():
        # Match an actual test executable, not a benchmark task name such as
        # ``mica_worker_pytest-dev__pytest-7168``.
        test_process = is_test_process_command(command)
        if elapsed <= max_seconds or not test_process:
            continue
        managed = managed_descendant(pid)
        orphan = False
        if ppid == 1 and elapsed > 3600:
            try:
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                cwd = ""
            orphan = cwd.startswith("/root/.cache/mica/swebench_repos/image_oci_")
        if not managed and not orphan:
            continue
        note(
            f"terminating overlong {'managed' if managed else 'orphan'} pytest "
            f"pid={pid} pgid={pgid} elapsed={elapsed}s command={command}"
        )
        try:
            os.killpg(pgid, signal.SIGTERM) if pgid == pid else os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def ensure_gpt_stack() -> None:
    spawn(
        GBASE / "runtime_stack/queue-service.pid",
        GBASE / "runtime_stack/queue-service.log",
        ["bash", str(CODE / "scripts/supervise_yingboyun_gptoss_services.sh")],
        env={"ROOT": str(GBASE / "runtime_stack"), "SERVICES_ONLY": "1",
             "ACT_MAX_NUM_SEQS": "2", "DUAL_ACT_LAYOUT": "1",
             "HOOK_GPU_MEMORY_UTILIZATION": "0.25"},
        guards=(GBASE / "runtime_stack/supervisor.pid",),
    )


def ensure_qwen_stack() -> None:
    spawn(
        QBASE / "runtime_stack/queue-service.pid",
        QBASE / "runtime_stack/queue-service.log",
        ["bash", str(CODE / "scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh")],
        env={
            "ROOT": str(QBASE / "runtime_stack"),
            "SERVICES_ONLY": "1", "TWO_GPU_SPLIT_LAYOUT": "1", "ACT_MAX_NUM_SEQS": "2",
            "DUAL_ACT_LAYOUT": "1", "HOOK_GPU_MEMORY_UTILIZATION": "0.25",
        },
        guards=(QBASE / "runtime_stack/supervisor.pid",),
    )


def ensure_qwen_calibration() -> bool:
    calibration = QBASE / "new_l2_calibration/frozen_multisignal_gate.json"
    if calibration.is_file():
        return True
    spawn(
        QBASE / "new_l2_calibration/queue.pid",
        QBASE / "new_l2_calibration/calibration.log",
        [
            PY, str(CODE / "scripts/calibrate_new_l2_multisignal.py"),
            "--trajectories", str(QTRAIN / "work/failed_trajectories"),
            "--labels-results", str(QTRAIN / "work/results/results.jsonl"),
            "--output-dir", str(QBASE / "new_l2_calibration"),
            "--model", "qwen35-4b", "--dataset", "swe_lite",
            "--served-model", "/root/data/models/Qwen3.5-4B",
        ],
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
             "LITELLM_LOCAL_MODEL_COST_MAP": "true"},
    )
    return False


def freeze_qwen_knowledge() -> bool:
    frozen_manifest = QBASE / "new_l2_knowledge/reused_mi_skills_manifest.json"
    reuse_reason = (
        "User authorized Qwen3.5-4B to reuse its original frozen train-derived "
        "MI library and skills under the same new-L1/L2/L3 protocol as "
        "GPTOSS-20B on 2026-09-16."
    )
    if frozen_manifest.is_file():
        prior = json.loads(frozen_manifest.read_text(encoding="utf-8"))
        if prior.get("frozen") is not True or prior.get("reuse_authorized") is not True:
            raise RuntimeError("existing Qwen knowledge manifest is not authorized and frozen")
        prior_reason = str(prior.get("reuse_reason") or "").strip()
        if not prior_reason:
            raise RuntimeError("existing Qwen knowledge manifest has no reuse provenance")
        # Preserve the already-frozen provenance text verbatim.  The inventory
        # validator below still checks every skill/MI/source digest.
        reuse_reason = prior_reason
    return call(
        [
            SYS, "-S", str(CODE / "scripts/freeze_authorized_reused_mi_skills.py"),
            "--skills-dir", str(QTRAIN / "skills"),
            "--mi-docs-dir", str(CODE / "docs/mi_doc_library"),
            "--source-manifest", str(QTRAIN / "l1_experience/frozen_manifest.json"),
            "--output-dir", str(QBASE / "new_l2_knowledge"),
            "--reuse-reason", reuse_reason,
        ],
        QBASE / "new_l2_knowledge/freeze.log",
    )


def qwen_l1_worker_restart_reason(log_silence_seconds: float) -> str | None:
    """Return a conservative restart reason for a silent Qwen L1 shard.

    Individual repository tests may legitimately run for up to 30 minutes, so
    the watchdog leaves a 15-minute margin before treating a live launcher as
    wedged.  Completed case rows are durable and the shard runner resumes them.
    """
    if log_silence_seconds >= 2700:
        return "worker_log_silent_over_45_minutes"
    return None


def recover_stalled_qwen_l1_workers() -> None:
    for backend in ("agentracer", "llmjudge"):
        merged = QBASE / f"new_l1_{backend}/merged/generation/results.jsonl"
        if merged.is_file():
            continue
        tail = qwen_agentracer_tail_tasks() if backend == "agentracer" else {}
        lanes = ("tail0", "tail1") if tail else ("lane0", "lane1")
        for lane in lanes:
            root = QBASE / f"new_l1_{backend}/lanes/{lane}"
            task_file = QBASE / "new_l1_tasks" / f"{backend}_{lane}.json"
            ledger = root / "generation/results.jsonl"
            if task_file.is_file() and task_ledger_complete(task_file, ledger):
                continue
            pid_file = root / "launcher.pid"
            log_file = root / "worker.log"
            if not pid_alive(pid_file) or not log_file.is_file():
                continue
            reason = qwen_l1_worker_restart_reason(
                time.time() - log_file.stat().st_mtime
            )
            if reason is None:
                continue
            pid = int(pid_file.read_text().strip())
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(
                    b"\0", b" "
                ).decode(errors="replace")
                process_group = os.getpgid(pid)
            except (OSError, ValueError):
                continue
            expected = (
                f"launch_qwen35_4b_new_l1_agentracer_tail.sh {lane}"
                if tail else
                f"launch_qwen35_4b_new_l1_shard.sh {backend} {lane[-1]}"
            )
            if expected not in command or process_group != pid:
                raise RuntimeError(
                    f"refusing to recycle unowned Qwen L1 worker pid={pid}"
                )
            note(
                f"Qwen L1 {backend} lane{lane} stalled ({reason}); "
                f"terminate owned process group={process_group} and resume durable cases"
            )
            os.killpg(process_group, signal.SIGTERM)


def ensure_qwen_l1() -> tuple[Path, Path]:
    recover_stalled_qwen_l1_workers()
    task_root = QBASE / "new_l1_tasks"
    task_root.mkdir(parents=True, exist_ok=True)
    unresolved = ids(QUNRES)
    base_config = (QBASE / 'runtime_stack/runtime/qwen35-4b-swe-lite-formal.yaml').read_text()
    llmjudge_gpu0_config = task_root / "llmjudge_gpu0_runtime_config.yaml"
    if (
        llmjudge_gpu0_config.exists()
        and llmjudge_gpu0_config.read_text() != base_config
    ):
        raise RuntimeError("Qwen GPU0 LLMJudge serving configuration changed")
    if not llmjudge_gpu0_config.exists():
        llmjudge_gpu0_config.write_text(base_config)
    tail_tasks = qwen_agentracer_tail_tasks()
    if tail_tasks:
        agentracer_gpu1_config = task_root / "agentracer_gpu1_runtime_config.yaml"
        gpu1_config = base_config.replace(
            "http://127.0.0.1:8000/v1", "http://127.0.0.1:8020/v1"
        )
        if agentracer_gpu1_config.exists() and agentracer_gpu1_config.read_text() != gpu1_config:
            raise RuntimeError("Qwen GPU1 AgentTracer serving configuration changed")
        if not agentracer_gpu1_config.exists():
            agentracer_gpu1_config.write_text(gpu1_config)
    for backend in ("agentracer", "llmjudge"):
        routed_config = base_config.replace('http://127.0.0.1:8000/v1',
            'http://127.0.0.1:%s/v1' % (8000 if backend == 'agentracer' else 8020))
        config_file = task_root / f'{backend}_runtime_config.yaml'
        if config_file.exists() and config_file.read_text() != routed_config:
            raise RuntimeError('Qwen lane serving configuration changed')
        if not config_file.exists():
            config_file.write_text(routed_config)
        for lane in (0, 1):
            path = task_root / f"{backend}_lane{lane}.json"
            expected = unresolved[lane::2]
            if not path.is_file():
                path.write_text(json.dumps(expected, indent=2) + "\n")
            elif ids(path) != expected:
                raise RuntimeError(f"frozen Qwen task shard changed: {path}")
            root = QBASE / f"new_l1_{backend}/lanes/lane{lane}"
            ledger = root / "generation/results.jsonl"
            if backend == "agentracer" and tail_tasks:
                continue
            if task_ledger_complete(path, ledger):
                continue
            spawn(
                root / "queue.pid", root / "queue.log",
                ["bash", str(CODE / "scripts/launch_qwen35_4b_new_l1_shard.sh"),
                 backend, str(lane)],
                guards=(root / "launcher.pid",),
            )
    for lane, expected in tail_tasks.items():
        path = task_root / f"agentracer_{lane}.json"
        if not path.is_file():
            path.write_text(json.dumps(expected, indent=2) + "\n")
        elif ids(path) != expected:
            raise RuntimeError(f"frozen Qwen AgentTracer tail shard changed: {path}")
        root = QBASE / f"new_l1_agentracer/lanes/{lane}"
        if task_ledger_complete(path, root / "generation/results.jsonl"):
            continue
        spawn(
            root / "queue.pid", root / "queue.log",
            ["bash", str(CODE / "scripts/launch_qwen35_4b_new_l1_agentracer_tail.sh"), lane],
            guards=(root / "launcher.pid",),
        )
    outputs = []
    for backend in ("agentracer", "llmjudge"):
        output = QBASE / f"new_l1_{backend}/merged/generation/results.jsonl"
        if not output.is_file():
            source_args = []
            for path in qwen_l1_source_ledgers(backend):
                lane_name = path.parts[-3]
                source_args.extend(["--source", f"{lane_name}={path}"])
            call(
                [
                    SYS, "-S", str(CODE / "scripts/merge_sharded_rewind_results.py"),
                    "--task-ids", str(QUNRES),
                    *source_args,
                    "--output", str(output),
                    "--manifest", str(output.parents[1] / "MERGE_MANIFEST.json"),
                    "--method", f"L1-{backend}",
                ],
                output.parents[1] / "merge.log",
            )
        outputs.append(output)
    return outputs[0], outputs[1]


def _prior_main() -> int:
    terminate_overlong_managed_tests()
    g_l3_generated = all(
        prediction_ready(
            GBASE / f"new_l3_official_eval/predictions/{model}/predictions.jsonl",
            150,
        )
        for model in (
            "gptoss20b-new-l3-agentracer-test150",
            "gptoss20b-new-l3-llmjudge-test150",
        )
    )
    if not g_l3_generated:
        ensure_gpt_stack()
        if not service_ports_ready():
            set_status("gptoss_services", "GPTOSS Act/MI endpoints starting under recovery supervisor")
            return 0
    # GPTOSS new L1
    g_at_results, g_j_results = ensure_gpt_l1()
    g_at_model = "gptoss20b-paired-l1-agentracer-test106"
    g_j_model = "gptoss20b-paired-l1-llmjudge-test106"
    g_at_allowed_empty = {"django__django-14997"}
    g_j_allowed_empty = {"matplotlib__matplotlib-25498"}
    g_at_pred = PAIR / f"l1_agentracer/official_eval/predictions/{g_at_model}/predictions.jsonl"
    g_j_pred = PAIR / f"l1_llmjudge/official_eval/predictions/{g_j_model}/predictions.jsonl"
    if g_at_results.is_file() and not prediction_ready(
        g_at_pred, 106, g_at_allowed_empty
    ):
        export_rewind(
            g_at_results, GUNRES, g_at_pred, g_at_model, require_nonempty=False
        )
    if g_j_results.is_file() and not prediction_ready(
        g_j_pred, 106, g_j_allowed_empty
    ):
        export_rewind(
            g_j_results, GUNRES, g_j_pred, g_j_model, require_nonempty=False
        )
    if not prediction_ready(
        g_at_pred, 106, g_at_allowed_empty
    ) or not prediction_ready(g_j_pred, 106, g_j_allowed_empty):
        agent_progress = combined_rewind_count(
            GUNRES,
            [
                PAIR / "l1_agentracer/generation/results.jsonl",
                PAIR / "l1_agentracer_empty_patch_retry/attempt1/lane0/generation/results.jsonl",
                PAIR / "l1_agentracer_empty_patch_retry/attempt1/lane1/generation/results.jsonl",
            ],
        )
        judge_progress = combined_rewind_count(
            GUNRES,
            [
                PAIR / "l1_llmjudge/generation/results.jsonl",
                PAIR / "l1_llmjudge_shards/lane0/generation/results.jsonl",
                PAIR / "l1_llmjudge_shards/lane1/generation/results.jsonl",
            ],
        )
        set_status(
            "gptoss_l1",
            f"AgentTracer={agent_progress}/106, LLMJudge={judge_progress}/106; "
            "nonempty retry active",
        )
        return 0
    start_eval(
        GUNRES, PAIR / "l1_llmjudge/official_eval/predictions",
        PAIR / "l1_llmjudge/official_eval/evaluation", [g_j_model],
    )
    # The user explicitly accepted one repeatedly empty AgentTracer patch as
    # unresolved, so the old strict-nonempty AgentTracer evaluator handoff is
    # intentionally bypassed for this audited terminal exception.
    start_eval(
        GUNRES, PAIR / "l1_agentracer/official_eval/predictions",
        PAIR / "l1_agentracer/official_eval/evaluation", [g_at_model],
    )

    # GPTOSS new L2
    call(["bash", str(CODE / "scripts/launch_gptoss20b_new_online_arms.sh"), "all"],
         GBASE / "l2-launch.log")
    g_l2_at = l2_count(GBASE / "new_l2_agentracer/generation/results.jsonl")
    g_l2_j = l2_count(GBASE / "new_l2_llm_judge/generation/results.jsonl")
    if g_l2_at < 150 or g_l2_j < 150:
        set_status("gptoss_l2", f"L2-AgentTracer={g_l2_at}/150, L2-LLMJudge={g_l2_j}/150")
        return 0
    g_l2_models = {
        "agentracer": "gptoss20b-new-l2-agentracer-test150",
        "llmjudge": "gptoss20b-new-l2-llmjudge-test150",
    }
    g_l2_pred, g_l2_eval = stage_l2_predictions(
        GBASE, GBASE / "new_l2_official_eval",
        g_l2_models["agentracer"], g_l2_models["llmjudge"],
    )
    start_eval(ALL150, g_l2_pred, g_l2_eval, list(g_l2_models.values()))
    if not (g_l2_eval / "OFFICIAL_COMPLETE").is_file():
        set_status("gptoss_l2_eval", "CPU L2 eval active; next L3 is unchanged pre-case-only")
        return 0

    return main()

    # GPTOSS new L3
    if not prepare_l3(
        base=GBASE, model_id="gptoss-20b", all_test=ALL150,
        l2_eval=g_l2_eval, l2_models=g_l2_models,
    ):
        set_status("gptoss_l3", "L2 official eval complete; finishing current L3 batch before final input freeze")
        return 0
    if not start_l3(GBASE, "gptoss20b"):
        parts = []
        for backend in ("agentracer", "llmjudge"):
            root = GBASE / f"new_l3_{backend}"
            task_file = root / "fallback_input/fallback_tasks.json"
            parts.append(
                f"{backend}={rewind_count(task_file, root / 'fallback/generation/results.jsonl')}"
                f"/{len(ids(task_file))}"
            )
        set_status("gptoss_l3", ", ".join(parts))
        return 0
    g_l3_models = {
        "agentracer": "gptoss20b-new-l3-agentracer-test150",
        "llmjudge": "gptoss20b-new-l3-llmjudge-test150",
    }
    g_l3_pred, g_l3_eval = compose_l3(
        base=GBASE, all_test=ALL150, l2_eval=g_l2_eval,
        l2_models=g_l2_models, l3_models=g_l3_models,
    )
    start_eval(ALL150, g_l3_pred, g_l3_eval, list(g_l3_models.values()))

    # Preserve the user-requested model boundary: Qwen must not start until
    # both GPTOSS L3 variants have completed official evaluation, not merely
    # finished GPU generation and handed predictions to the CPU evaluator.
    if not (g_l3_eval / "OFFICIAL_COMPLETE").is_file():
        set_status(
            "gptoss_l3_official_eval",
            "both L3 arms generated; CPU official eval active; Qwen is gated",
        )
        return 0

    return run_qwen_sequence(g_l3_eval)


def run_qwen_sequence(g_l3_eval: Path) -> int:
    from yingboyun_l3_pre_case import ensure, stop_services

    if not stop_services(sys.modules[__name__], GBASE):
        set_status("switching_to_qwen", "Releasing two GPTOSS L3 Act replicas")
        return 0
    # The 2026-09-19 experiment order explicitly skips Qwen3.5-4B L3.
    # Keep CPU L2 official evaluation independent of the GPU handoff.
    if all(
        l2_count(QBASE / f"{arm}/generation/results.jsonl") >= 150
        for arm in ("new_l2_agentracer", "new_l2_llm_judge")
    ):
        models = {
            "agentracer": "qwen35-4b-new-l2-agentracer-test150",
            "llmjudge": "qwen35-4b-new-l2-llmjudge-test150",
        }
        pred, evaluation = stage_l2_predictions(
            QBASE, QBASE / "new_l2_official_eval", *models.values()
        )
        start_eval(QALL150, pred, evaluation, list(models.values()))
        supervisor = QBASE / "runtime_stack/supervisor.pid"
        if pid_alive(supervisor):
            os.kill(int(supervisor.read_text()), signal.SIGTERM)
            set_status("qwen35_9b_handoff", "Qwen4B L2 complete; releasing its Act/MI services")
            return 0
        set_status(
            "qwen35_9b_handoff",
            "Qwen4B L2 complete; L3 skipped by request; CPU L2 eval continues; "
            "Qwen9B train-only skills and paired L1 are next",
        )
        return 0
    # Hand GPUs from GPTOSS to Qwen only after GPTOSS L3 official eval is final.
    if not stop_gpt_services():
        set_status("switching_to_qwen", "GPT L3 official eval complete; releasing GPT services")
        return 0
    ensure_qwen_stack()
    if not qwen_ready():
        set_status("qwen_services", "Qwen Act/MI endpoints starting under recovery supervisor")
        return 0
    if not ensure_qwen_calibration():
        set_status("qwen_calibration", "model-specific train/dev multi-signal calibration active")
        return 0
    if not freeze_qwen_knowledge():
        set_status("qwen_knowledge", "frozen knowledge inventory failed validation; retry armed")
        return 0

    # Qwen new L1
    q_at_results, q_j_results = ensure_qwen_l1()
    if not q_at_results.is_file() or not q_j_results.is_file():
        q_agent_progress = combined_rewind_count(
            QUNRES,
            qwen_l1_source_ledgers("agentracer"),
        )
        q_judge_progress = combined_rewind_count(
            QUNRES,
            qwen_l1_source_ledgers("llmjudge"),
        )
        set_status(
            "qwen_l1",
            f"AgentTracer={q_agent_progress}/75, LLMJudge={q_judge_progress}/75",
        )
        return 0
    q_l1_models = {
        "agentracer": "qwen35-4b-new-l1-agentracer-test75",
        "llmjudge": "qwen35-4b-new-l1-llmjudge-test75",
    }
    q_l1_pred = QBASE / "new_l1_official_eval/predictions"
    for backend, result in (("agentracer", q_at_results), ("llmjudge", q_j_results)):
        target = q_l1_pred / q_l1_models[backend] / "predictions.jsonl"
        if not prediction_ready(target, 75):
            export_rewind(result, QUNRES, target, q_l1_models[backend])
    start_eval(
        QUNRES, q_l1_pred, QBASE / "new_l1_official_eval/evaluation",
        list(q_l1_models.values()),
    )

    # Qwen new L2
    from l2_disjoint_lanes import prepare as prepare_lanes, merge as merge_lanes
    if not prepare_lanes(QBASE, ids(QALL150), QBASE/'runtime_stack/runtime/qwen35-4b-swe-lite-formal.yaml'):
        set_status('qwen_l2_draining_for_lanes', 'Waiting for legacy worker case commits')
        return 0
    merge_lanes(QBASE, ids(QALL150), {
        'new_l2_agentracer': 'qwen35-4b-new-l2-agentracer-test150',
        'new_l2_llm_judge': 'qwen35-4b-new-l2-llmjudge-test150'})
    call(["bash", str(CODE / "scripts/launch_qwen35_4b_new_online_arms.sh"), "all"],
         QBASE / "l2-launch.log")
    q_l2_at = l2_count(QBASE / "new_l2_agentracer/generation/results.jsonl")
    q_l2_j = l2_count(QBASE / "new_l2_llm_judge/generation/results.jsonl")
    if q_l2_at < 150 or q_l2_j < 150:
        set_status("qwen_l2", f"L2-AgentTracer={q_l2_at}/150, L2-LLMJudge={q_l2_j}/150")
        return 0
    q_l2_models = {
        "agentracer": "qwen35-4b-new-l2-agentracer-test150",
        "llmjudge": "qwen35-4b-new-l2-llmjudge-test150",
    }
    q_l2_pred, q_l2_eval = stage_l2_predictions(
        QBASE, QBASE / "new_l2_official_eval",
        q_l2_models["agentracer"], q_l2_models["llmjudge"],
    )
    start_eval(QALL150, q_l2_pred, q_l2_eval, list(q_l2_models.values()))
    if not (q_l2_eval / "OFFICIAL_COMPLETE").is_file():
        set_status("qwen_l2_eval", "CPU L2 eval active; next L3 is pre-case-only, not terminal L1")
        return 0

    return run_qwen_sequence(g_l3_eval)

    # Qwen new L3
    if not prepare_l3(
        base=QBASE, model_id="qwen35-4b", all_test=QALL150,
        l2_eval=q_l2_eval, l2_models=q_l2_models,
    ):
        set_status("qwen_l3", "L2 official eval complete; finishing current L3 batch before final input freeze")
        return 0
    if not start_l3(QBASE, "qwen35_4b"):
        parts = []
        for backend in ("agentracer", "llmjudge"):
            root = QBASE / f"new_l3_{backend}"
            task_file = root / "fallback_input/fallback_tasks.json"
            parts.append(
                f"{backend}={rewind_count(task_file, root / 'fallback/generation/results.jsonl')}"
                f"/{len(ids(task_file))}"
            )
        set_status("qwen_l3", ", ".join(parts))
        return 0
    q_l3_models = {
        "agentracer": "qwen35-4b-new-l3-agentracer-test150",
        "llmjudge": "qwen35-4b-new-l3-llmjudge-test150",
    }
    q_l3_pred, q_l3_eval = compose_l3(
        base=QBASE, all_test=QALL150, l2_eval=q_l2_eval,
        l2_models=q_l2_models, l3_models=q_l3_models,
    )
    start_eval(QALL150, q_l3_pred, q_l3_eval, list(q_l3_models.values()))

    complete = all(
        marker.is_file()
        for marker in (
            g_l3_eval / "OFFICIAL_COMPLETE",
            QBASE / "new_l1_official_eval/evaluation/OFFICIAL_COMPLETE",
            q_l3_eval / "OFFICIAL_COMPLETE",
        )
    )
    if complete:
        STATUS.write_text(
            f"updated_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
            "state=complete\nphase=all_official_complete\n"
            "note=all requested generation and official evaluations complete\n"
        )
    else:
        set_status(
            "final_official_eval",
            "all GPU generation handed off; CPU eval supervisors auto-resume DinD/eval_error",
        )
    return 0


def main() -> int:
    from yingboyun_l3_pre_case import ensure

    if Path(
        "/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919/"
        "PRIORITY_REQUESTED"
    ).is_file():
        # The dedicated 2026-09-19 handoff owns GPU scheduling from here.
        # Do not let an older GPTOSS repair or Qwen4B L3 queue seize its cards.
        return 0

    if not (GBASE / "new_l2_official_eval/evaluation/OFFICIAL_COMPLETE").is_file():
        return _prior_main()
    terminate_overlong_managed_tests()
    g_l3_eval = GBASE / "l3_pre_case/evaluation"
    repair_request = GBASE / "l2_repaired_after_l3_20260917/REQUESTED.json"
    if repair_request.is_file():
        from yingboyun_l2_repaired_handoff import ensure_repaired_sequence
        return ensure_repaired_sequence(sys.modules[__name__])
    if not ensure(sys.modules[__name__], GBASE, "gptoss20b", GTRAIN, ALL150,
                  GBASE / "runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml"):
        return 0
    return run_qwen_sequence(g_l3_eval)


if __name__ == "__main__":
    lock_path = Path("/root/.cache/mica/two_model_new_mica_sequence.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        raise SystemExit(main())
