#!/usr/bin/env python3
"""Qwen4B L2 -> Qwen9B train-only skills -> paired new L1 -> CPU eval.

Run once a minute.  Only this supervisor owns the Qwen9B training and L1
workers; it never restarts a finished case or changes a frozen locator result.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

CODE = Path("/root/MICA/code_ready")
sys.path.insert(0, str(CODE / "scripts"))
import supervise_yingboyun_two_model_new_mica_sequence as legacy  # noqa: E402
from l2_disjoint_lanes import merge as merge_q4_lanes  # noqa: E402
from supervise_qwen_l2_incremental_official_eval import stop_partial_for_full  # noqa: E402

ROOT = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919")
FEEDBACK_V3 = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923")
Q4 = Path("/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916")
SOURCE = Path("/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b")
TRAINED = ROOT / "skills_training/artifacts/qwen35_9b/swe_lite"
STATUS = ROOT / "handoff.status"
Q36 = Path("/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921")
Q36_SOURCE = Q36 / "frozen_source"
Q36_MODEL = Path("/root/data1/models/Qwen3.6-35B-A3B")
Q36_TRAINED = Path(
    "/root/data1/experiments/qwen36_35b_a3b_skills_training/"
    "artifacts/qwen36_35b_a3b/swe_lite"
)
PY = "/root/data/mica_runtime/venvs/mica-root/bin/python"
SYS = "/usr/bin/python3"


def state(phase: str, note: str) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_name(f".{STATUS.name}.{os.getpid()}")
    temporary.write_text(
        f"updated_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        f"phase={phase}\nnote={note}\n"
    )
    temporary.replace(STATUS)


def latest(path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(row.get("task_id") or "")
            if task_id:
                result[task_id] = row
    return result


def live_pid(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(path.read_text())
        os.kill(pid, 0)
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
            return pid
    except (OSError, ValueError):
        pass
    return None


def spawn(pidfile: Path, log: Path, command: list[str], env: dict[str, str]) -> None:
    if live_pid(pidfile):
        return
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as stream:
        process = subprocess.Popen(
            command, cwd=CODE, env={**os.environ, **env},
            stdout=stream, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
    pidfile.write_text(f"{process.pid}\n")


def q4_generation_complete() -> bool:
    return all(
        legacy.l2_count(Q4 / f"{arm}/generation/results.jsonl") == 150
        for arm in ("new_l2_agentracer", "new_l2_llm_judge")
    )


def supervise_q4_l2() -> None:
    complete = q4_generation_complete()
    if not complete:
        log = ROOT / "qwen4b_l2_relaunch.log"
        with log.open("ab") as stream:
            subprocess.run(
                ["bash", str(CODE / "scripts/launch_qwen35_4b_new_online_arms.sh"), "all"],
                cwd=CODE, stdout=stream, stderr=subprocess.STDOUT, check=False,
            )
    elif all(
        (Q4 / arm / "generation/predictions.jsonl").is_file()
        and sum(1 for _ in (Q4 / arm / "generation/predictions.jsonl").open()) == 150
        for arm in ("new_l2_agentracer", "new_l2_llm_judge")
    ):
        return
    merge_q4_lanes(Q4, legacy.ids(legacy.QALL150), {
        "new_l2_agentracer": "qwen35-4b-new-l2-agentracer-test150",
        "new_l2_llm_judge": "qwen35-4b-new-l2-llmjudge-test150",
    })


def stage_q4_eval() -> bool:
    pairs = (
        ("new_l2_agentracer", "qwen35-4b-new-l2-agentracer-test150"),
        ("new_l2_llm_judge", "qwen35-4b-new-l2-llmjudge-test150"),
    )
    for arm, _ in pairs:
        source = Q4 / arm / "generation/predictions.jsonl"
        if not source.is_file() or sum(1 for _ in source.open()) != 150:
            return False
    predictions, evaluation = legacy.stage_l2_predictions(
        Q4, Q4 / "new_l2_official_eval", pairs[0][1], pairs[1][1]
    )
    stop_partial_for_full()
    legacy.start_eval(
        legacy.QALL150, predictions, evaluation, [name for _, name in pairs]
    )
    return True


def q4_stack_released() -> bool:
    # First let the Qwen4B worker and service supervisors exit normally.
    for arm in ("new_l2_agentracer", "new_l2_llm_judge"):
        for lane in (0, 1):
            if live_pid(Q4 / arm / "lanes" / f"lane{lane}/worker.pid"):
                return False
    pidfile = Q4 / "runtime_stack/supervisor.pid"
    pid = live_pid(pidfile)
    if pid:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        if b"supervise_yingboyun_qwen35_4b_formal_layers.sh" not in command:
            raise RuntimeError(f"refusing to stop unexpected Qwen4B supervisor {pid}")
        os.kill(pid, signal.SIGTERM)
        return False
    for port in (8000, 8020):
        request = subprocess.run(
            ["curl", "--noproxy", "*", "-fsS", "--max-time", "2",
             f"http://127.0.0.1:{port}/v1/models"],
            capture_output=True, text=True, check=False,
        )
        if request.returncode == 0 and "Qwen3.5-4B" in request.stdout:
            return False
    return True


def skills_frozen() -> bool:
    manifest = TRAINED / "frozen_manifest.json"
    audit = TRAINED / "ARTIFACT_AUDIT.json"
    if not (manifest.is_file() and audit.is_file()):
        return False
    try:
        manifest_row = json.loads(manifest.read_text())
        return (
            (
                manifest_row.get("status") == "frozen"
                or manifest_row.get("frozen") is True
            )
            and json.loads(audit.read_text()).get("valid") is True
        )
    except json.JSONDecodeError:
        return False


def model_ready() -> bool:
    try:
        import urllib.request
        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/models",
            headers={"Authorization": "Bearer token-mica"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            ids = {row["id"] for row in json.load(response)["data"]}
        return ids == {"/root/data/models/Qwen3.5-9B"}
    except (OSError, ValueError, KeyError):
        return False


def hook_ready(port: int, mode: str) -> bool:
    """Require the real same-model hook to be fully loaded before calibration."""
    try:
        import urllib.request

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=3
        ) as response:
            row = json.load(response)
        return (
            row.get("status") == "ok"
            and row.get("model_loaded") is True
            and row.get("mode") == mode
            and row.get("model") == "/root/data/models/Qwen3.5-9B"
            and row.get("evidence") == "direct_model_internal"
        )
    except (OSError, ValueError, KeyError):
        return False


def services_ready() -> bool:
    return (
        model_ready()
        and hook_ready(8011, "attention")
        and hook_ready(8012, "hidden_states")
    )


def result_count(backend: str, run_root: Path = ROOT) -> int:
    result = latest(run_root / f"new_l1_{backend}/generation/results.jsonl")
    selected = set(json.loads((SOURCE / "frozen/test_unresolved.json").read_text()))
    count = 0
    for task_id, row in result.items():
        if task_id not in selected or row.get("ca_analysis_failed"):
            continue
        if str(row.get("final_failure_reason") or "").lower() in {
            "infrastructure", "empty_patch_retry_required"
        }:
            continue
        for step in reversed(row.get("rounds") or []):
            trajectory = Path(str(step.get("new_trajectory_path") or ""))
            if not trajectory.is_file():
                continue
            for item in trajectory.read_text(errors="replace").splitlines():
                try:
                    record = json.loads(item)
                except json.JSONDecodeError:
                    continue
                if record.get("record_type") == "finish" and str(record.get("final_patch") or "").strip():
                    count += 1
                    break
            else:
                continue
            break
    return count


def completed_l1_predictions() -> tuple[Path, list[str]] | None:
    models = [
        "qwen35-9b-new-l1-agentracer-test90",
        "qwen35-9b-new-l1-llmjudge-test90",
    ]
    pred = ROOT / "new_l1_official_eval/predictions"
    if all(legacy.prediction_ready(pred / model / "predictions.jsonl", 90) for model in models):
        return pred, models
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def q36_preflight() -> tuple[bool, str]:
    marker = Q36_MODEL / ".verified_995ad96eacd98c81ed38be0c5b274b04031597b0"
    required = (
        marker,
        Q36_SOURCE / "unresolved.json",
        Q36_SOURCE / "diagnoses/agenttracer/results.jsonl",
        Q36_SOURCE / "diagnoses/llm_judge/results.jsonl",
        Q36_TRAINED / "frozen_manifest.json",
        Q36_TRAINED / "ARTIFACT_AUDIT.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return False, f"missing Qwen36 artifact: {missing[0]}"
    try:
        selected = json.loads((Q36_SOURCE / "unresolved.json").read_text())
        manifest = json.loads((Q36_TRAINED / "frozen_manifest.json").read_text())
        audit = json.loads((Q36_TRAINED / "ARTIFACT_AUDIT.json").read_text())
    except json.JSONDecodeError as exc:
        return False, f"invalid Qwen36 JSON artifact: {exc}"
    if len(selected) != 64 or len(set(selected)) != 64:
        return False, f"Qwen36 baseline-unresolved selection is not 64 unique cases: {len(selected)}"
    for backend, directory in (
        ("agentracer", "agenttracer"),
        ("llm_judge", "llm_judge"),
    ):
        rows = latest(Q36_SOURCE / f"diagnoses/{directory}/results.jsonl")
        if set(rows) != set(selected):
            return False, f"Qwen36 {backend} diagnosis coverage does not equal test64"
        if any(str(row.get("feedback_model") or "") != "Qwen3.6-35B-A3B" for row in rows.values()):
            return False, f"Qwen36 {backend} diagnosis contains another model"
    if manifest.get("frozen") is not True or audit.get("valid") is not True:
        return False, "Qwen36 train-only skills are not frozen/audit-valid"
    return True, "Qwen36 model, 64+64 same-model diagnoses, and frozen skills validated"


def q36_cache_ready() -> bool:
    manifest_path = Q36 / "frozen_mi_cache/manifest.json"
    results = Q36 / "frozen_mi_cache/results.jsonl"
    calibration = Q36 / "calibration/frozen_multisignal_gate.json"
    if not (manifest_path.is_file() and results.is_file() and calibration.is_file()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        gate = json.loads(calibration.read_text())
    except json.JSONDecodeError:
        return False
    return (
        manifest.get("frozen") is True
        and manifest.get("record_count", 0) >= 128
        and manifest.get("results_sha256") == sha256_file(results)
        and gate.get("frozen") is True
        and gate.get("calibration_split") in {"train", "dev", "train_dev"}
        and int(gate.get("heldout_test_observation_count") or 0) == 0
    )


def q36_model_ready() -> bool:
    try:
        import urllib.request

        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/models",
            headers={"Authorization": "Bearer token-mica"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            ids = {row["id"] for row in json.load(response)["data"]}
        return ids == {str(Q36_MODEL)}
    except (OSError, ValueError, KeyError):
        return False


def qwen9b_gpu_processes_present() -> bool:
    result = subprocess.run(
        ["ps", "-eo", "args="], capture_output=True, text=True, check=False,
    )
    return any(
        "/root/data/models/Qwen3.5-9B" in line
        and ("vllm" in line or "hookllm_server.py" in line)
        for line in result.stdout.splitlines()
    )


def q36_result_count(backend: str) -> int:
    result = latest(Q36 / f"new_l1_{backend}/generation/results.jsonl")
    selected = set(json.loads((Q36_SOURCE / "unresolved.json").read_text()))
    count = 0
    for task_id, row in result.items():
        if task_id not in selected or row.get("ca_analysis_failed"):
            continue
        if str(row.get("final_failure_reason") or "").lower() in {
            "infrastructure", "empty_patch_retry_required",
        }:
            continue
        for step in reversed(row.get("rounds") or []):
            trajectory = Path(str(step.get("new_trajectory_path") or ""))
            if not trajectory.is_file():
                continue
            for line in trajectory.read_text(errors="replace").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    record.get("record_type") == "finish"
                    and str(record.get("final_patch") or "").strip()
                ):
                    count += 1
                    break
            else:
                continue
            break
    return count


def completed_q36_predictions() -> tuple[Path, list[str]] | None:
    models = [
        "qwen36-35b-a3b-new-l1-agentracer-test64",
        "qwen36-35b-a3b-new-l1-llmjudge-test64",
    ]
    predictions = Q36 / "new_l1_official_eval/predictions"
    if all(legacy.prediction_ready(predictions / model / "predictions.jsonl", 64) for model in models):
        return predictions, models
    return None


def handoff_after_l1(predictions: Path, models: list[str]) -> None:
    legacy.start_eval(
        SOURCE / "frozen/test_unresolved.json", predictions,
        ROOT / "new_l1_official_eval/evaluation", models,
    )
    pidfile = ROOT / "runtime_stack/supervisor.pid"
    pid = live_pid(pidfile)
    if pid:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        if b"supervise_yingboyun_qwen35_4b_formal_layers.sh" not in command:
            raise RuntimeError(f"refusing to stop unexpected Qwen9B service supervisor {pid}")
        os.kill(pid, signal.SIGTERM)
        state("qwen9b_eval_qwen36_handoff", "Qwen9B L1 generated; CPU eval active; releasing GPU stack")
        return
    if qwen9b_gpu_processes_present():
        state(
            "qwen9b_eval_qwen36_handoff",
            "Qwen9B L1 CPU eval active; waiting for owned Act/MI child processes to release GPUs",
        )
        return
    ready, note = q36_preflight()
    if not ready:
        state("qwen36_method_preflight_blocked", f"Qwen9B CPU eval active; {note}")
        return
    if not q36_cache_ready():
        spawn(
            Q36 / "probe_cache.pid",
            Q36 / "logs/probe_cache_launcher.log",
            ["bash", str(CODE / "scripts/prepare_qwen36_frozen_mi_cache.sh")],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        cache_status = Q36 / "probe_cache.status"
        detail = cache_status.read_text().split("note=", 1)[-1].splitlines()[0] \
            if cache_status.is_file() else "starting sequential TP=2 direct MI collection"
        state("qwen36_probe_cache", f"Qwen9B CPU eval active; {detail}")
        return
    q36_completed = completed_q36_predictions()
    if q36_completed is not None:
        legacy.start_eval(
            Q36_SOURCE / "unresolved.json",
            q36_completed[0],
            Q36 / "new_l1_official_eval/evaluation",
            q36_completed[1],
        )
        service_pidfile = Q36 / "runtime/service.pid"
        service_pid = live_pid(service_pidfile)
        if service_pid:
            command = Path(f"/proc/{service_pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"supervise_qwen36_new_l1_services.sh" not in command:
                raise RuntimeError(f"refusing to stop unexpected Qwen36 service {service_pid}")
            os.kill(service_pid, signal.SIGTERM)
            state("qwen36_eval", "both Qwen36 L1 arms generated; CPU official eval active; releasing GPUs")
            return
        state("qwen36_eval", "both Qwen36 L1 arms generated; CPU official eval active")
        return
    if not q36_model_ready():
        service_status = Q36 / "runtime/service.status"
        if service_status.is_file() and "phase=blocked\n" in service_status.read_text():
            state("qwen36_services_blocked", service_status.read_text().split("note=", 1)[-1].splitlines()[0])
            return
        spawn(
            Q36 / "runtime/service.pid",
            Q36 / "runtime/service_launcher.log",
            ["bash", str(CODE / "scripts/supervise_qwen36_new_l1_services.sh")],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        state("qwen36_services", "loading same-model BF16 Act service across GPU0,1 with TP=2")
        return
    for backend in ("agentracer", "llmjudge"):
        if q36_result_count(backend) < 64:
            spawn(
                Q36 / f"new_l1_{backend}/launcher.pid",
                Q36 / f"new_l1_{backend}/handoff_launcher.log",
                ["bash", str(CODE / "scripts/launch_qwen36_new_l1.sh"), backend],
                {"HF_HUB_OFFLINE": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "true"},
            )
    at = q36_result_count("agentracer")
    judge = q36_result_count("llmjudge")
    if at < 64 or judge < 64:
        state(
            "qwen36_l1_generation",
            f"L1-AgentTracer={at}/64, L1-LLMJudge={judge}/64; same-model pure diagnoses reused",
        )
        return
    q36_models = {
        "agentracer": "qwen36-35b-a3b-new-l1-agentracer-test64",
        "llmjudge": "qwen36-35b-a3b-new-l1-llmjudge-test64",
    }
    q36_predictions = Q36 / "new_l1_official_eval/predictions"
    for backend, model in q36_models.items():
        output = q36_predictions / model / "predictions.jsonl"
        if not legacy.prediction_ready(output, 64):
            if not legacy.export_rewind(
                Q36 / f"new_l1_{backend}/generation/results.jsonl",
                Q36_SOURCE / "unresolved.json", output, model,
            ):
                state("qwen36_l1_export", f"{backend} nonempty-patch export failed; retry only affected cases")
                return
    legacy.start_eval(
        Q36_SOURCE / "unresolved.json",
        q36_predictions,
        Q36 / "new_l1_official_eval/evaluation",
        list(q36_models.values()),
    )
    state("qwen36_eval", "both Qwen36 L1 arms generated; CPU official eval started")


def main() -> None:
    supervise_q4_l2()
    if not q4_generation_complete():
        at = legacy.l2_count(Q4 / "new_l2_agentracer/generation/results.jsonl")
        judge = legacy.l2_count(Q4 / "new_l2_llm_judge/generation/results.jsonl")
        state("waiting_qwen4b_l2", f"AgentTracer={at}/150, LLMJudge={judge}/150; no Qwen4B L3")
        return
    if not stage_q4_eval():
        state("staging_qwen4b_l2_eval", "generation 150/150; waiting for frozen predictions")
        return
    if not q4_stack_released():
        state("qwen4b_gpu_handoff", "CPU official eval active; waiting for owned 4B GPU workers/services to exit")
        return
    if not (TRAINED / "preparation_manifest.json").is_file():
        state("qwen9b_training_preparation", "train150 export incomplete; no test data used")
        return
    if not (ROOT / "frozen_localizations/manifest.json").is_file():
        state("qwen9b_localization_preflight", "90/90 pure-method diagnoses not yet frozen")
        return
    if not skills_frozen():
        training_status = ROOT / "skills_training/supervisor.status"
        if training_status.is_file() and "state=blocked\n" in training_status.read_text():
            state("qwen9b_skills_blocked", training_status.read_text().split("note=", 1)[-1].splitlines()[0])
            return
        env = {
            "ROOT": str(ROOT / "skills_training"),
            "MODEL_SEQUENCE": "qwen35_9b",
            "SKIP_PREPARE_EXISTING": "1",
            "SKIP_OFFICIAL_GATE": "1",
            "SKIP_ORDINARY_REMAINING": "1",
            "PARALLEL_GT_LANES": "2",
            "ACT_GPU": "0", "ATTENTION_GPU": "1", "HIDDEN_GPU": "1",
            "ACT_MAX_MODEL_LEN": "32768",
            "FOUR_GPU_LAYOUT": "0",
            "LITELLM_LOCAL_MODEL_COST_MAP": "true", "HF_HUB_OFFLINE": "1",
        }
        spawn(
            ROOT / "skills_training/supervisor.pid",
            ROOT / "skills_training/handoff_launcher.log",
            ["bash", str(CODE / "scripts/supervise_yingboyun_lite_skills_training.sh")], env,
        )
        progress = TRAINED / "work/training_state.json"
        requested = json.loads(progress.read_text()).get("requested") if progress.is_file() else "?"
        recorded = json.loads(progress.read_text()).get("recorded") if progress.is_file() else "?"
        state("qwen9b_skills_training", f"train-only GT-assisted skills: {recorded}/{requested} cases recorded")
        return
    if live_pid(ROOT / "skills_training/supervisor.pid"):
        state("qwen9b_skills_handoff", "frozen skills ready; waiting for training GPU services to release")
        return
    if (ROOT / "feedback_v3_rerun_active").is_file():
        # The historical 90/90 L1 run remains immutable. Supervise the paired
        # corrected-feedback rerun separately instead of releasing its GPUs.
        if (ROOT / "feedback_v3_pause_for_eval").is_file():
            state(
                "qwen9b_feedback_v3_eval_gate",
                "GPU generation paused for paired CPU official eval; do not relaunch workers",
            )
            return
        if not services_ready():
            env = {
                "ROOT": str(ROOT / "runtime_stack"),
                "TRAIN_ROOT": str(ROOT / "skills_training/artifacts/qwen35_9b"),
                "QWEN_COMPARISON": str(SOURCE),
                "TEST_TRAJECTORIES": str(SOURCE / "frozen/trajectories"),
                "MODEL": "/root/data/models/Qwen3.5-9B", "MODEL_KEY": "qwen35_9b",
                "CONFIG": str(ROOT / "runtime_stack/runtime/qwen35-9b-swe-lite-formal.yaml"),
                "SERVICES_ONLY": "1", "TWO_GPU_SPLIT_LAYOUT": "1",
                "ACT_MAX_NUM_SEQS": "2", "ACT_MAX_MODEL_LEN": "32768",
                "LITELLM_LOCAL_MODEL_COST_MAP": "true", "HF_HUB_OFFLINE": "1",
            }
            spawn(
                ROOT / "runtime_stack/supervisor.pid",
                ROOT / "runtime_stack/feedback_v3_service_launcher.log",
                ["bash", str(CODE / "scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh")],
                env,
            )
            state("qwen9b_feedback_v3_services", "restoring Qwen9B Act/MI services on GPU0-1")
            return
        counts = {}
        for backend in ("agentracer", "llmjudge"):
            counts[backend] = result_count(backend, FEEDBACK_V3)
            if counts[backend] < 90:
                spawn(
                    FEEDBACK_V3 / f"new_l1_{backend}/launcher.pid",
                    FEEDBACK_V3 / f"new_l1_{backend}/bootstrap.log",
                    ["bash", str(CODE / "scripts/launch_qwen35_9b_new_l1.sh"), backend],
                    {
                        "MICA_L1_OUTPUT_ROOT": str(FEEDBACK_V3),
                        "MICA_L1_PROTOCOL_REVISION": "qwen35_9b_l1_verbatim_pure_locator_mi_skills_20260923_v3",
                        "MICA_L1_EXP_TAG": f"qwen35-9b-{backend}-test90-pure-locator-v3",
                        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
                    },
                )
        if min(counts.values()) < 90:
            state(
                "qwen9b_feedback_v3_rerun",
                f"L1-AgentTracer={counts['agentracer']}/90, "
                f"L1-LLMJudge={counts['llmjudge']}/90; GPU0-1 supervised",
            )
            return
        if any(live_pid(FEEDBACK_V3 / f"new_l1_{backend}/launcher.pid")
               for backend in ("agentracer", "llmjudge")):
            state("qwen9b_feedback_v3_finalizing", "90/90 each; waiting for launcher exit")
            return
        predictions = FEEDBACK_V3 / "official_eval/predictions"
        models = []
        for backend in ("agentracer", "llmjudge"):
            model = f"qwen35-9b-{backend}-test90-pure-locator-v3"
            output = predictions / model / "predictions.jsonl"
            if not legacy.prediction_ready(output, 90):
                if not legacy.export_rewind(
                    FEEDBACK_V3 / f"new_l1_{backend}/generation/results.jsonl",
                    SOURCE / "frozen/test_unresolved.json", output, model,
                ):
                    state("qwen9b_feedback_v3_export_blocked", f"{backend} has invalid predictions")
                    return
            models.append(model)
        legacy.start_eval(
            SOURCE / "frozen/test_unresolved.json", predictions,
            FEEDBACK_V3 / "official_eval/evaluation", models,
        )
        service_pid = live_pid(ROOT / "runtime_stack/supervisor.pid")
        if service_pid:
            command = Path(f"/proc/{service_pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"supervise_yingboyun_qwen35_4b_formal_layers.sh" not in command:
                raise RuntimeError(f"refusing to stop unexpected Qwen9B service {service_pid}")
            os.kill(service_pid, signal.SIGTERM)
            state("qwen9b_feedback_v3_eval", "90/90 each; CPU eval started; releasing GPU stack")
            return
        if qwen9b_gpu_processes_present():
            state("qwen9b_feedback_v3_eval", "CPU eval active; waiting for GPU stack exit")
            return
        (ROOT / "feedback_v3_rerun_active").unlink()
        state("qwen9b_feedback_v3_eval", "90/90 each; CPU eval active; GPU stack released")
        return
    completed = completed_l1_predictions()
    if completed is not None:
        handoff_after_l1(*completed)
        return
    if not services_ready():
        service_status = ROOT / "runtime_stack/supervisor.status"
        if service_status.is_file() and "state=blocked\n" in service_status.read_text():
            state("qwen9b_services_blocked", service_status.read_text().split("note=", 1)[-1].splitlines()[0])
            return
        env = {
            "ROOT": str(ROOT / "runtime_stack"),
            "TRAIN_ROOT": str(ROOT / "skills_training/artifacts/qwen35_9b"),
            "QWEN_COMPARISON": str(SOURCE),
            "TEST_TRAJECTORIES": str(SOURCE / "frozen/trajectories"),
            "MODEL": "/root/data/models/Qwen3.5-9B", "MODEL_KEY": "qwen35_9b",
            "CONFIG": str(ROOT / "runtime_stack/runtime/qwen35-9b-swe-lite-formal.yaml"),
            "SERVICES_ONLY": "1", "TWO_GPU_SPLIT_LAYOUT": "1",
            "ACT_MAX_NUM_SEQS": "2", "ACT_MAX_MODEL_LEN": "32768",
            "LITELLM_LOCAL_MODEL_COST_MAP": "true",
            "HF_HUB_OFFLINE": "1",
        }
        spawn(
            ROOT / "runtime_stack/supervisor.pid",
            ROOT / "runtime_stack/handoff_launcher.log",
            ["bash", str(CODE / "scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh")], env,
        )
        state(
            "qwen9b_services",
            "starting/validating same-model Act and both direct MI hooks on two GPUs",
        )
        return
    calibration = ROOT / "calibration/frozen_multisignal_gate.json"
    if not calibration.is_file():
        spawn(
            ROOT / "calibration/queue.pid", ROOT / "calibration/calibration.log",
            [PY, str(CODE / "scripts/calibrate_new_l2_multisignal.py"),
             "--trajectories", str(TRAINED / "work/failed_trajectories"),
             "--labels-results", str(TRAINED / "work/results/results.jsonl"),
             "--output-dir", str(ROOT / "calibration"),
             "--model", "qwen35-9b", "--dataset", "swe_lite",
             "--served-model", "/root/data/models/Qwen3.5-9B"],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
             "LITELLM_LOCAL_MODEL_COST_MAP": "true"},
        )
        state("qwen9b_calibration", "fitting MI thresholds from this model's train/dev only")
        return
    for backend in ("agentracer", "llmjudge"):
        if result_count(backend) < 90:
            spawn(
                ROOT / f"new_l1_{backend}/launcher.pid",
                ROOT / f"new_l1_{backend}/handoff_launcher.log",
                ["bash", str(CODE / "scripts/launch_qwen35_9b_new_l1.sh"), backend],
                {"HF_HUB_OFFLINE": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "true"},
            )
    at, judge = result_count("agentracer"), result_count("llmjudge")
    if at < 90 or judge < 90:
        state("qwen9b_l1_generation", f"L1-AgentTracer={at}/90, L1-LLMJudge={judge}/90; pure diagnoses reused")
        return
    models = {
        "agentracer": "qwen35-9b-new-l1-agentracer-test90",
        "llmjudge": "qwen35-9b-new-l1-llmjudge-test90",
    }
    pred = ROOT / "new_l1_official_eval/predictions"
    for backend, model in models.items():
        output = pred / model / "predictions.jsonl"
        if not legacy.prediction_ready(output, 90):
            if not legacy.export_rewind(
                ROOT / f"new_l1_{backend}/generation/results.jsonl",
                SOURCE / "frozen/test_unresolved.json", output, model,
            ):
                state("qwen9b_l1_export", f"{backend} nonempty-patch export failed; retry only affected cases")
                return
    handoff_after_l1(pred, list(models.values()))


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "handoff.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        main()
