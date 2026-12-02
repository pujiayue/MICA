"""Fail-closed handoff: never start an unverified L2 revision after L3."""
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import urllib.request
from l2_disjoint_lanes import prepare as prepare_lanes, merge as merge_lanes


def dual_gpu_ready():
    try:
        req = urllib.request.Request('http://127.0.0.1:8020/v1/models',
                                     headers={'Authorization': 'Bearer token-mica'})
        with urllib.request.urlopen(req, timeout=3) as response:
            return {x['id'] for x in json.load(response)['data']} == {'/root/data/gpt-oss-20b'}
    except (OSError, ValueError, KeyError):
        return False


def ensure_dual_layout(s):
    """Upgrade only the drained, owned GPTOSS service supervisor once."""
    pidfile = s.GBASE/'runtime_stack/supervisor.pid'
    if not s.pid_alive(pidfile):
        return True
    pid = int(pidfile.read_text())
    proc = Path(f'/proc/{pid}')
    env = (proc/'environ').read_bytes().split(b'\0')
    if b'DUAL_ACT_LAYOUT=1' in env:
        return True
    cmd = (proc/'cmdline').read_bytes()
    if b'supervise_yingboyun_gptoss_services.sh' not in cmd:
        raise RuntimeError('refusing to migrate an unowned service supervisor')
    marker = s.GBASE/'runtime_stack/DUAL_LAYOUT_RESTART_REQUESTED.json'
    if not marker.exists() or json.loads(marker.read_text()).get('pid') != pid:
        marker.write_text(json.dumps({'pid': pid, 'requested_at': time.time(),
                                     'reason': 'drained L2; two disjoint workers per physical Act GPU'})+'\n')
        os.kill(pid, signal.SIGTERM)
    s.set_status('repaired_l2_dual_gpu_migration', 'Legacy workers committed; upgrading managed service layout')
    return False


def verified_release(code, root):
    path = root / "READY.json"
    if not path.is_file():
        return False
    release = json.loads(path.read_text())
    if release.get("tests_passed") is not True or release.get("revision") != "l2_repaired_v2":
        return False
    return all(hashlib.sha256((code / name).read_bytes()).hexdigest() == digest
               for name, digest in release["code_sha256"].items()) and (
        hashlib.sha256((root / "calibration/frozen_multisignal_gate.json").read_bytes()).hexdigest()
        == release["calibration_sha256"]) and (
        hashlib.sha256((root / "runtime_config.yaml").read_bytes()).hexdigest()
        == release["config_sha256"])


def worker_restart_reason(log_silence_seconds: float, wait_channel: str) -> str | None:
    """Return a narrowly scoped reason for recycling a stalled L2 worker."""
    if log_silence_seconds >= 300 and wait_channel.startswith("ldlm_flock"):
        return "shared_storage_lock_wait_over_5_minutes"
    if log_silence_seconds >= 2700:
        return "worker_log_silent_over_45_minutes"
    return None


def watchdog(s, root):
    # Only restart our exact v2 worker. Never touch L3/eval/unrelated processes.
    for arm, lane in ((a, i) for a in ("new_l2_agentracer", "new_l2_llm_judge") for i in (0, 1)):
        lane_root = root / arm / 'lanes' / f'lane{lane}'
        pidfile, log = lane_root / "worker.pid", lane_root / "worker.log"
        if not s.pid_alive(pidfile) or not log.exists():
            continue
        pid = int(pidfile.read_text())
        silence = time.time() - log.stat().st_mtime
        try:
            wait_channel = Path(f"/proc/{pid}/wchan").read_text().strip()
        except OSError:
            wait_channel = ""
        reason = worker_restart_reason(silence, wait_channel)
        if reason is None:
            continue  # official per-branch TestSpec can legitimately take 30 minutes
        # setproctitle() used by the runner erases /proc cmdline/environ.
        # The lane-specific stdout FD and exclusive lane lock remain usable
        # ownership evidence after that rewrite.
        if (Path(os.readlink(f'/proc/{pid}/fd/1')).resolve() != log.resolve()
                or Path(os.readlink(f'/proc/{pid}/cwd')).resolve() != s.CODE.resolve()):
            raise RuntimeError("refusing to recover unowned worker")
        s.note(
            f"v2 L2 worker stalled ({reason}); terminate owned pid={pid}, "
            "resume committed cases next tick"
        )
        os.killpg(pid, signal.SIGTERM) if os.getpgid(pid) == pid else os.kill(pid, signal.SIGTERM)


def ensure_repaired_sequence(s):
    from yingboyun_l3_pre_case import ensure, stop_services
    root = s.GBASE / "l2_repaired_after_l3_20260917"
    ensure(s, s.GBASE, "gptoss20b", s.GTRAIN, s.ALL150,
           s.GBASE / "runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml")
    l3_prediction = s.GBASE / "l3_pre_case/predictions/gptoss20b-l3-pre-case-test150-20260917/predictions.jsonl"
    if not l3_prediction.is_file():
        return 0
    rows = [json.loads(line) for line in l3_prediction.read_text().splitlines() if line.strip()]
    if len(rows) != 150 or {r["instance_id"] for r in rows} != set(s.ids(s.ALL150)):
        raise RuntimeError("L3 handoff requires all 150 frozen predictions")
    if not verified_release(s.CODE, root):
        s.set_status("repaired_l2_awaiting_release", "L3 generated 150/150; CPU eval continues; verified code release required")
        return 0
    if not prepare_lanes(root, s.ids(s.ALL150), root/'runtime_config.yaml'):
        s.set_status('repaired_l2_draining_for_lanes', 'Waiting for legacy case commits; no duplicate workers launched')
        return 0
    merge_lanes(root, s.ids(s.ALL150))
    at = s.l2_count(root / "new_l2_agentracer/generation/results.jsonl")
    judge = s.l2_count(root / "new_l2_llm_judge/generation/results.jsonl")
    if at == 150 and judge == 150:
        models = ["gptoss20b-new-l2-agentracer-test150-repaired-v2",
                  "gptoss20b-new-l2-llmjudge-test150-repaired-v2"]
        pred, evaluation = s.stage_l2_predictions(root, root / "official_eval", *models)
        s.start_eval(s.ALL150, pred, evaluation, models)
        # Official evaluation is CPU/DinD work and does not provide inputs to
        # the already-frozen Qwen methods.  Once GPTOSS L2 generation and the
        # independent L3 evaluation are complete, hand the idle GPUs to Qwen
        # while this evaluator continues in parallel.
        if (s.GBASE / "l3_pre_case/evaluation/OFFICIAL_COMPLETE").is_file():
            s.note(
                "GPTOSS repaired-L2 CPU eval continues in parallel; handing "
                "idle GPUs to the frozen Qwen sequence"
            )
            return s.run_qwen_sequence(s.GBASE / "l3_pre_case/evaluation")
        s.set_status(
            "repaired_l2_official_eval",
            "Both repaired L2 arms generated 150/150; CPU official eval active; "
            "Qwen waits only for independent GPTOSS L3 evaluation",
        )
        return 0
    if not stop_services(s, s.GBASE):
        s.set_status("repaired_l2_handoff", "L3 generated; releasing its two owned Act replicas")
        return 0
    if not ensure_dual_layout(s):
        return 0
    s.ensure_gpt_stack()
    if not s.service_ports_ready() or not dual_gpu_ready():
        s.set_status("repaired_l2_services", "Starting GPTOSS Act + real MI services; L3 CPU eval independent")
        return 0
    watchdog(s, root)
    monitored = [s.CODE / name for name in (
        "mica/evaluation/dual_agent_runner.py", "mica/evaluation/new_l2_live_runtime.py",
        "mica/evaluation/three_layer_scheduler.py")]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in monitored)).hexdigest()
    for arm, lane in ((a, i) for a in ("new_l2_agentracer", "new_l2_llm_judge") for i in (0, 1)):
        marker = root / arm / 'lanes' / f'lane{lane}' / "INFRASTRUCTURE_CIRCUIT_OPEN.json"
        if not marker.exists():
            continue
        error = json.loads(marker.read_text())
        if error.get("code_digest") == digest:
            s.set_status("repaired_l2_runtime_error", f"{arm}: {error.get('last_error')}; circuit open, completed results preserved")
            return 0
        # A tested code repair permits resuming; archive the prior alert.
        marker.rename(marker.with_name(f"INFRASTRUCTURE_CIRCUIT_RECOVERED_{time.time_ns()}.json"))
    s.call(["env", f"L2_RUN_ROOT={root}",
            f"L2_CONFIG={root / 'runtime_config.yaml'}",
            f"L2_CALIBRATION={root / 'calibration/frozen_multisignal_gate.json'}",
            "L2_PROTOCOL_REVISION=l2_repaired_v2", "L2_MODEL_SUFFIX=-repaired-v2",
            "bash", str(s.CODE / "scripts/launch_gptoss20b_new_online_arms.sh"), "all"],
           root / "launcher.log")
    s.set_status("repaired_l2_running", f"AgentTracer={at}/150 GPU0 x2 lanes; LLMJudge={judge}/150 GPU1 x2 lanes; case-disjoint; cap=10; reject-unvalidated redo")
    return 0
