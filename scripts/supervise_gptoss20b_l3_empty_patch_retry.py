#!/usr/bin/env python3
"""Recover GPTOSS L3 empty patches without admitting empties to evaluation.

The original 150-case artifacts stay immutable.  This supervisor freezes the
set classified as ``empty_patch``, runs fresh-workspace L3 attempts in four
disjoint lanes on the two existing Act endpoints, and only publishes a merged
150-case prediction set once every replacement patch is non-empty.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


CODE = Path("/root/MICA/code_ready")
PY = "/root/data/mica_runtime/venvs/mica-root/bin/python"
BASE = Path(
    "/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917/"
    "l3_pre_case"
)
ROOT = BASE / "empty_patch_retry_v2_20260917"
SOURCE_MODEL = "gptoss20b-l3-pre-case-test150-20260917"
RETRY_MODEL = "gptoss20b-l3-pre-case-nonempty-v2-test150-20260917"
SOURCE_STATUS = BASE / "evaluation/models" / SOURCE_MODEL / "status"
SOURCE_PREDICTIONS = BASE / "predictions" / SOURCE_MODEL / "predictions.jsonl"
ALL150 = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/"
    "gptoss20b/frozen/test150.txt"
)
TASKS = CODE / "integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
TRAIN_ROOT = Path(
    "/root/data/mica_experiments/yingboyun_lite_skills_training/"
    "artifacts/gptoss20b"
)
INITIAL_MAX_EMPTY_RETRIES = 5
# The first recovery pass showed that two otherwise healthy semantic cases
# needed more than five fresh attempts.  Extending the bounded budget must not
# rewrite the already-frozen source manifest, so the extension is recorded in
# a separate immutable artifact below.
INTERMEDIATE_MAX_EMPTY_RETRIES = 10
MAX_EMPTY_RETRIES = 15
STALE_WORKER_SECONDS = 45 * 60


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [line.strip() for line in text.splitlines() if line.strip()]
    return [str(value) for value in payload]


def latest(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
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


def nonempty_complete(row: dict) -> bool:
    return (
        row.get("generation_complete") is True
        and bool(str(row.get("final_patch") or "").strip())
    )


def pid_alive(path: Path) -> bool:
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (OSError, ValueError):
        return False


def endpoint_healthy(port: int) -> bool:
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer token-mica"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            models = {row["id"] for row in json.load(response)["data"]}
        return models == {"/root/data/gpt-oss-20b"}
    except Exception:
        return False


def source_empty_cases() -> list[str]:
    ordered = ids(ALL150)
    empty: set[str] = set()
    for path in SOURCE_STATUS.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("official_classification") == "empty_patch":
            empty.add(str(row["instance_id"]))
    selected = [case for case in ordered if case in empty]
    if len(selected) != 70 or len(empty) != 70:
        raise RuntimeError(
            f"expected frozen source empty set of 70, got selected={len(selected)} "
            f"unique={len(empty)}"
        )
    return selected


def prepare() -> list[str]:
    selected = source_empty_cases()
    payload = {
        "schema_version": 1,
        "source_model": SOURCE_MODEL,
        "source_empty_count": 70,
        "source_status_sha256": hashlib.sha256(
            "".join(
                path.read_text(encoding="utf-8")
                for path in sorted(SOURCE_STATUS.glob("*.json"))
            ).encode()
        ).hexdigest(),
        "retry_model": RETRY_MODEL,
        "method_id": "L3",
        "algorithm": "frozen_experience_pre_case",
        "model_and_sampling_unchanged": True,
        "corrections": [
            "explicit_software_repair_task_contract",
            "absolute_path_tool_contract",
            "nonempty_patch_completion_gate",
            "fresh_workspace_empty_patch_retry",
        ],
        "max_empty_patch_retries": INITIAL_MAX_EMPTY_RETRIES,
        "cases": selected,
    }
    manifest = ROOT / "SOURCE_EMPTY_CASES.json"
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if manifest.is_file() and manifest.read_text(encoding="utf-8") != encoded:
        raise RuntimeError("frozen L3 empty-patch retry manifest changed")
    if not manifest.is_file():
        atomic_write(manifest, encoded)
    extension = ROOT / "BUDGET_EXTENSION.json"
    extension_payload = json.dumps({
        "schema_version": 1,
        "original_max_empty_patch_retries": INITIAL_MAX_EMPTY_RETRIES,
        "effective_max_empty_patch_retries": INTERMEDIATE_MAX_EMPTY_RETRIES,
        "reason": (
            "continue isolated fresh-workspace recovery without allowing an "
            "empty patch into predictions or official evaluation"
        ),
        "method_model_sampling_unchanged": True,
    }, indent=2, sort_keys=True) + "\n"
    if extension.is_file() and extension.read_text(encoding="utf-8") != extension_payload:
        raise RuntimeError("frozen L3 retry budget extension changed")
    if not extension.is_file():
        atomic_write(extension, extension_payload)
    extension_v2 = ROOT / "BUDGET_EXTENSION_V2.json"
    extension_v2_payload = json.dumps({
        "schema_version": 1,
        "original_max_empty_patch_retries": INTERMEDIATE_MAX_EMPTY_RETRIES,
        "effective_max_empty_patch_retries": MAX_EMPTY_RETRIES,
        "reason": (
            "recover the three semantic holdouts after fixing base-commit-relative "
            "patch capture and constraining repeated browse-only attempts"
        ),
        "method_model_sampling_unchanged": True,
        "patch_capture": "index_vs_task_base_commit",
    }, indent=2, sort_keys=True) + "\n"
    if (
        extension_v2.is_file()
        and extension_v2.read_text(encoding="utf-8") != extension_v2_payload
    ):
        raise RuntimeError("frozen L3 second retry budget extension changed")
    if not extension_v2.is_file():
        atomic_write(extension_v2, extension_v2_payload)

    for lane in range(4):
        lane_root = ROOT / f"lane{lane}"
        selection = "\n".join(selected[lane::4]) + "\n"
        select_path = lane_root / "select.txt"
        if select_path.is_file() and select_path.read_text() != selection:
            raise RuntimeError(f"frozen lane ownership changed: lane{lane}")
        if not select_path.is_file():
            atomic_write(select_path, selection)
        source_config = BASE / f"lane{lane}/config.yaml"
        config_text = source_config.read_text(encoding="utf-8")
        old_port = 8000 + lane % 2
        new_port = 8000 if lane % 2 == 0 else 8020
        config_text = config_text.replace(
            f"http://127.0.0.1:{old_port}/v1",
            f"http://127.0.0.1:{new_port}/v1",
        )
        config_path = lane_root / "config.yaml"
        if config_path.is_file() and config_path.read_text() != config_text:
            raise RuntimeError(f"frozen retry config changed: lane{lane}")
        if not config_path.is_file():
            atomic_write(config_path, config_text)
    return selected


def spawn_worker(lane: int, docker_host: str) -> None:
    lane_root = ROOT / f"lane{lane}"
    pid_file = lane_root / "worker.pid"
    if pid_alive(pid_file):
        return
    log_path = lane_root / "worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({
        "MICA_TRAIN_ROOT": str(TRAIN_ROOT),
        "DOCKER_HOST": docker_host,
        "MICA_AUDITED_DOCKER_HOSTS": docker_host,
        "DOCKER_API_VERSION": "1.45",
        "MICA_AGENT_OCI_RECORD_ROOT": (
            "/root/data/swebench_lite_official_images/.agent_prebuild_oci/records"
        ),
        "MICA_AUTO_RESTORE_AGENT_IMAGE": "1",
        "MICA_DIRECT_OCI_TESTBED": "1",
        "MICA_DIND_RUNTIME_LOCK": (
            "/root/data/mica_experiments/swebench_lite_prebuild/"
            "baseline-docker-runtime.lock"
        ),
        "MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE": "1",
        "MICA_BUILDKIT_ONLY": "1",
        "MICA_PROTOCOL_REVISION": "l3_nonempty_patch_retry_v3_20260917",
        "MICA_ACT_PHYSICAL_GPUS": str(lane % 2),
        "MICA_SERVING_TP_SIZE": "1",
        "MICA_SERVING_PRECISION": "mxfp4",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
        "UV_OFFLINE": "1",
        "PYTHONPATH": str(CODE),
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
        "PAGER": "cat", "GIT_PAGER": "cat", "SYSTEMD_PAGER": "cat",
    })
    command = [
        PY, str(CODE / "scripts/run_formal_mica_online_swe_20260826.py"),
        "--method", "L3", "--dataset", "swe_lite",
        "--config", str(lane_root / "config.yaml"),
        "--select", str(lane_root / "select.txt"),
        "--tasks", str(TASKS),
        "--output-dir", str(lane_root / "generation"),
        "--model-name", RETRY_MODEL,
        "--max-empty-patch-retries", str(MAX_EMPTY_RETRIES),
    ]
    handle = log_path.open("ab")
    process = subprocess.Popen(
        command, cwd=CODE, env=environment, stdin=subprocess.DEVNULL,
        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
    )
    handle.close()
    atomic_write(pid_file, f"{process.pid}\n")


def empty_attempts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if task_id and row.get("final_failure_reason") in {
            "empty_patch_retry_required", "empty_patch_retry_exhausted",
        }:
            counts[task_id] = counts.get(task_id, 0) + 1
    return counts


def lane_progress(lane: int) -> tuple[int, int, int, int]:
    lane_root = ROOT / f"lane{lane}"
    selected = ids(lane_root / "select.txt")
    journal: list[dict] = []
    path = lane_root / "generation/results.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                journal.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows = {
        str(row.get("task_id")): row for row in journal if row.get("task_id")
    }
    counts = empty_attempts(journal)
    complete = sum(nonempty_complete(rows.get(case, {})) for case in selected)
    hard_exhausted = sum(
        not nonempty_complete(rows.get(case, {}))
        and counts.get(case, 0) >= MAX_EMPTY_RETRIES
        for case in selected
    )
    retryable = len(selected) - complete - hard_exhausted
    return complete, len(selected), retryable, hard_exhausted


def stop_stale_worker(lane: int) -> bool:
    """Stop only a verified owned L3 process group after 45 min of silence."""
    lane_root = ROOT / f"lane{lane}"
    pid_file = lane_root / "worker.pid"
    log_path = lane_root / "worker.log"
    if not pid_alive(pid_file) or not log_path.is_file():
        return False
    if time.time() - log_path.stat().st_mtime <= STALE_WORKER_SECONDS:
        return False
    pid = int(pid_file.read_text().strip())
    if os.getpgid(pid) != pid:
        raise RuntimeError(f"refusing to stop non-group-leader L3 worker: lane={lane}")
    fd_target = Path(f"/proc/{pid}/fd/1")
    try:
        stdout_path = Path(os.readlink(fd_target)).resolve()
    except OSError as exc:
        raise RuntimeError(f"cannot verify L3 worker stdout ownership: lane={lane}") from exc
    if stdout_path != log_path.resolve():
        raise RuntimeError(f"refusing to stop unowned L3 worker: lane={lane}")
    os.killpg(pid, 15)
    event = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "lane": lane,
        "pid": pid,
        "reason": "worker_log_silent_over_45_minutes",
        "journal_preserved": True,
        "fresh_workspace_retry": True,
    }
    events = ROOT / "watchdog_events.jsonl"
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def merge_predictions(selected: list[str]) -> Path:
    original = {
        str(row["instance_id"]): row
        for row in (
            json.loads(line)
            for line in SOURCE_PREDICTIONS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    replacements: dict[str, dict] = {}
    for lane in range(4):
        for case, row in latest(ROOT / f"lane{lane}/generation/results.jsonl").items():
            if case in selected and nonempty_complete(row):
                replacements[case] = row
    if set(replacements) != set(selected):
        raise RuntimeError("refusing merge before all 70 replacement patches are non-empty")
    ordered = ids(ALL150)
    output_rows = []
    for case in ordered:
        patch = (
            str(replacements[case]["final_patch"])
            if case in replacements else str(original[case].get("model_patch") or "")
        )
        if not patch.strip():
            raise RuntimeError(f"empty patch survived final L3 merge: {case}")
        output_rows.append({
            "instance_id": case,
            "model_name_or_path": RETRY_MODEL,
            "model_patch": patch,
        })
    output = ROOT / "predictions" / RETRY_MODEL / "predictions.jsonl"
    atomic_write(
        output,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in output_rows),
    )
    provenance = {
        "source_model": SOURCE_MODEL,
        "retry_model": RETRY_MODEL,
        "original_patches": 80,
        "retried_nonempty_patches": 70,
        "final_nonempty_patches": 150,
        "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    atomic_write(
        ROOT / "MERGE_PROVENANCE.json",
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
    )
    return output


def start_eval() -> None:
    evaluation = ROOT / "evaluation"
    if (evaluation / "OFFICIAL_COMPLETE").is_file():
        return
    for name in ("supervisor.pid", "queue.pid"):
        if pid_alive(evaluation / name):
            return
    evaluation.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({
        "SELECT": str(ALL150),
        "PREDICTIONS_ROOT": str(ROOT / "predictions"),
        "OUTPUT_ROOT": str(evaluation),
        "MODELS": RETRY_MODEL,
    })
    handle = (evaluation / "queue.log").open("ab")
    process = subprocess.Popen(
        ["bash", str(CODE / "scripts/supervise_mica_official_eval_group.sh")],
        cwd=CODE, env=environment, stdin=subprocess.DEVNULL,
        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
    )
    handle.close()
    atomic_write(evaluation / "queue.pid", f"{process.pid}\n")


def write_status(state: str, note: str) -> None:
    atomic_write(
        ROOT / "supervisor.status",
        f"updated_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        f"state={state}\n"
        f"note={note}\n",
    )


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "supervisor.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    selected = prepare()
    progress = [lane_progress(lane) for lane in range(4)]
    if sum(done for done, _, _, _ in progress) == len(selected):
        merge_predictions(selected)
        start_eval()
        evaluation = ROOT / "evaluation"
        if (evaluation / "OFFICIAL_COMPLETE").is_file():
            write_status("complete", "70/70 recovered with non-empty patches; official full150 eval complete")
        else:
            write_status("evaluating", "70/70 recovered; merged set has 150/150 non-empty patches; official eval active")
        return 0
    sockets = list(Path("/var/ebcloud").glob("**/dind/docker.sock"))
    if not sockets:
        write_status("waiting_for_dind", "70-case retry armed; DinD socket unavailable")
        return 0
    unhealthy = [port for port in (8000, 8020) if not endpoint_healthy(port)]
    if unhealthy:
        write_status("waiting_for_act", f"Act endpoints unhealthy: {unhealthy}")
        return 0
    docker_host = "unix://" + str(sockets[0])
    restarted: list[int] = []
    for lane, (done, total, retryable, _) in enumerate(progress):
        if retryable and stop_stale_worker(lane):
            restarted.append(lane)
            continue
        if retryable:
            spawn_worker(lane, docker_host)
    hard_total = sum(hard for _, _, _, hard in progress)
    retryable_total = sum(retryable for _, _, retryable, _ in progress)
    state = "running" if retryable_total else "needs_diagnosis"
    write_status(
        state,
        "fresh-workspace retry; empty patches excluded from completion/eval; "
        + "; ".join(
            f"lane{lane}={done}/{total},retryable={retryable},exhausted={hard}"
            for lane, (done, total, retryable, hard) in enumerate(progress)
        )
        + (f"; watchdog_restarted={restarted}" if restarted else ""),
    )
    return 10 if hard_total and not retryable_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
