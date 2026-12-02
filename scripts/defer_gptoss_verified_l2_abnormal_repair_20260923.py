#!/usr/bin/env python3
"""Wait for owned GPU work to finish, then repair-audit L2 and officially grade it.

This is a 25-case *subset audit*, never a prospective all-test result. It does
not change the frozen gate, MI/skills library, Act settings, or old output.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import Request, urlopen


ROOT = Path('/new_disk4/jiayue_pu/MICA')
CODE = ROOT / 'code_ready'
PROJECT = ROOT / 'mica_project'
DATA = Path('/new_disk1/jiayue_pu_data')
OLD = DATA / 'mica_gptoss20b_verified_mini50_l2_current_step_20260922'
OUT = DATA / 'mica_gptoss20b_verified_mini50_l2_abnormal_repair_20260923'
ADAMAST = DATA / 'adamast_verified_mini50_20260923'
FULL_SELECT = CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt'
REPAIR_IDS = CODE / 'data/splits/gptoss20b_verified_mini50_l2_abnormal_repair_20260923.txt'
TASKS = PROJECT / 'data/swebench_verified_tasks.json'
TRAINED = DATA / 'mica_skills_training_mini50_20260915/gptoss20b_train350/swe_verified'
KNOWLEDGE = DATA / 'mica_new_verified_mini_matrix_20260915/gptoss20b/artifacts/K_L1_new'
PYTHON = ROOT / 'official_benchmarks/sources/openhands-benchmarks/.venv/bin/python'
HOOK_PYTHON = Path('/new_disk1/xinyan/micromamba/envs/qwen36/bin/python3')
HOOK_SCRIPT = PROJECT / 'scripts/hookllm_server.py'
STOP = OUT / 'STOP'


def status(state: str, **extra: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {'state': state, 'updated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **extra}
    temporary = OUT / f'.status.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(OUT / 'status.json')
    print(payload, flush=True)


def process_rows() -> list[tuple[int, str]]:
    rows = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            cmd = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue
        if cmd:
            rows.append((int(entry.name), cmd))
    return rows


def generation_pids(model: str) -> list[int]:
    needle = str(ADAMAST / model)
    return [pid for pid, cmd in process_rows()
            if 'run_ca_rewind_loop.py' in cmd and needle in cmd]


def completed_adamast(model: str) -> tuple[bool, list[str]]:
    missing = []
    for lane in ('newdisk1', 'emergency_sda'):
        root = ADAMAST / model
        selected = set(json.loads((root / f'select_{lane}.json').read_text()))
        results = root / lane / 'generation/results.jsonl'
        observed = set()
        if results.exists():
            for line in results.read_text(errors='replace').splitlines():
                try:
                    observed.add(json.loads(line)['task_id'])
                except (KeyError, ValueError, TypeError):
                    pass
        missing.extend(sorted(selected - observed))
    return not missing, missing


def service_ready(port: int) -> bool:
    try:
        req = Request(f'http://127.0.0.1:{port}/v1/models',
                      headers={'Authorization': 'Bearer token-mica'})
        with urlopen(req, timeout=8) as response:
            models = {str(row.get('id')) for row in json.load(response).get('data', [])}
        return 'gpt-oss-20b' in models or 'openai/gpt-oss-20b' in models
    except Exception:
        return False


def gpu_processes(index: int) -> set[int]:
    gpu_lines = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'], text=True,
    ).splitlines()
    uuid = next((part.split(',', 1)[1].strip() for part in gpu_lines
                 if int(part.split(',', 1)[0]) == index), None)
    if uuid is None:
        raise RuntimeError(f'GPU {index} not present')
    app_lines = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
         '--format=csv,noheader,nounits'], text=True,
    ).splitlines()
    return {int(parts[1]) for line in app_lines if (parts := [x.strip() for x in line.split(',', 1)])[0] == uuid and parts[1].isdigit()}


def release_finished_qwen4b_service() -> None:
    other_clients = [(pid, cmd) for pid, cmd in process_rows()
                     if ('qwen35_4b' in cmd or 'Qwen3.5-4B' in cmd)
                     and ('run_ca_rewind_loop.py' in cmd
                          or 'run_new_l2_swe_lite.py' in cmd
                          or 'run_formal_mica' in cmd)]
    if other_clients:
        raise RuntimeError(f'Qwen4B still has experiment clients: {[pid for pid, _ in other_clients]}')
    matches = [(pid, cmd) for pid, cmd in process_rows()
               if '/vllm serve ' in cmd and 'Qwen3.5-4B' in cmd and '--port 18121' in cmd]
    if len(matches) != 1:
        raise RuntimeError(f'expected one exact retired Qwen4B service, found {len(matches)}')
    pid = matches[0][0]
    pgid = os.getpgid(pid)
    members = set()
    for p, cmd in process_rows():
        try:
            if os.getpgid(p) != pgid:
                continue
        except ProcessLookupError:
            continue
        if not ('vllm serve ' in cmd or 'resource_tracker' in cmd
                or 'VLLM::EngineCore' in cmd):
            raise RuntimeError(f'Qwen4B process group contains unrelated PID {p}')
        members.add(p)
    occupied = gpu_processes(4)
    if not occupied or not occupied <= members:
        raise RuntimeError(f'GPU4 has unowned compute processes: {sorted(occupied - members)}')
    if generation_pids('qwen35_4b'):
        raise RuntimeError('Qwen4B generation still uses the service')
    status('releasing_completed_qwen4b_service', service_pid=pid, process_group=pgid)
    os.killpg(pgid, signal.SIGTERM)
    for _ in range(60):
        if not gpu_processes(4):
            return
        time.sleep(2)
    raise RuntimeError('Qwen4B service did not exit on SIGTERM; manual review required')


def hook_ready() -> bool:
    try:
        with urlopen('http://127.0.0.1:8011/health', timeout=8) as response:
            payload = json.load(response)
        return (payload.get('model') == 'gpt-oss-20b'
                and payload.get('mode') == 'combined'
                and str(payload.get('physical_gpu')) == '4'
                and payload.get('evidence') == 'direct_model_internal')
    except Exception:
        return False


def launch_hook() -> None:
    if hook_ready():
        return
    if not HOOK_PYTHON.is_file():
        raise RuntimeError('hook Python environment missing')
    # The hook launcher has a global stop mode; launch this one isolated hook
    # directly so unrelated hooks/services are never altered.
    env = dict(os.environ,
               CUDA_VISIBLE_DEVICES='4', MICA_HOOK_HS_LAYERS='8,16,24',
               PYTHONNOUSERSITE='1', VLLM_USE_V1='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = [str(HOOK_PYTHON), str(HOOK_SCRIPT), '--mode', 'combined',
               '--port', '8011', '--model-path', str(DATA / 'models/openai/gpt-oss-20b'),
               '--health-model-id', 'gpt-oss-20b',
               '--attention-config', str(ROOT / 'vLLM-Hook/model_configs/attention_tracker/GPTOSS-20B.json'),
               '--gpu-memory-utilization', '0.90', '--max-model-len', '4096']
    log = (OUT / 'hook.log').open('a')
    proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    status('loading_gptoss_mi_hook', hook_pid=proc.pid)
    for _ in range(120):
        if STOP.exists():
            raise RuntimeError('STOP requested')
        if hook_ready():
            return
        if proc.poll() is not None:
            raise RuntimeError(f'MI hook exited during startup: {proc.returncode}')
        time.sleep(10)
    raise RuntimeError('GPTOSS MI hook failed readiness within 20 minutes')


def runtime_environment() -> dict[str, str]:
    raw = subprocess.check_output(
        ['bash', '-c', 'source "$1" >/dev/null; env -0', 'bash',
         str(PROJECT / 'scripts/mica_runtime_env_20260814.sh')],
        env=dict(os.environ, MICA_DOCKER_PROFILE='newdisk1'),
    )
    env = {item.split(b'=', 1)[0].decode(): item.split(b'=', 1)[1].decode()
           for item in raw.split(b'\0') if b'=' in item}
    env.update(MICA_BUILDKIT_ONLY='1', MICA_BUILDKIT_VALIDATION='1',
               MICA_OFFICIAL_TESTSPEC_VALIDATION='1',
               MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE='1',
               MICA_AUTO_RESTORE_AGENT_IMAGE='0', MICA_PARALLEL_MI_PROBES='1',
               MICA_FORCE_EXTERNAL_FAISS='1',
               MICA_FAISS_PYTHON='/new_disk4/jiayue_pu/miniconda3/bin/python',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PIP_NO_INDEX='1', UV_OFFLINE='1',
               PYTHONNOUSERSITE='1', LITELLM_LOCAL_MODEL_COST_MAP='true')
    return env


def launch_logged(command: list[str], log: Path, env: dict[str, str]) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    stream = log.open('a')
    return subprocess.Popen(command, cwd=CODE, env=env, stdout=stream,
                            stderr=subprocess.STDOUT, start_new_session=True)


def lane_cases(lane: int) -> list[str]:
    full = FULL_SELECT.read_text().split()
    selected = set(REPAIR_IDS.read_text().split())
    return [case for index, case in enumerate(case for case in full if case in selected)
            if index % 2 == lane]


def launch_generation(env: dict[str, str]) -> list[subprocess.Popen]:
    children = []
    for lane in range(2):
        lane_root = OUT / f'lane{lane}'
        command = [str(PYTHON), '-u', str(CODE / 'scripts/run_new_l2_swe_lite.py'),
                   '--method', 'L2', '--config', str(OLD / f'runtime/dual_lane{lane}.yaml'),
                   '--select', str(FULL_SELECT), '--repair-ids', str(REPAIR_IDS),
                   '--tasks', str(TASKS), '--output-dir', str(lane_root / 'generation'),
                   '--calibration', str(OLD / 'artifacts/gptoss20b_swe_verified_current_step_q90_q99.json'),
                   '--skills-dir', str(TRAINED / 'skills'),
                   '--memory-dir', str(TRAINED / 'memory'),
                   '--knowledge-library', str(KNOWLEDGE / 'library.json'),
                   '--knowledge-manifest', str(KNOWLEDGE / 'manifest.json'),
                   '--expected-count', '50', '--model-name', 'openai/gpt-oss-20b',
                   '--model-id', 'gpt-oss-20b', '--dataset-id', 'swe_verified',
                   '--docker-profile-order', 'newdisk1,emergency_sda,prewarmed',
                   '--worker-index', str(lane), '--worker-count', '2']
        children.append(launch_logged(command, lane_root / 'generation.log', env))
    return children


def launch_official_eval(env: dict[str, str]) -> list[subprocess.Popen]:
    children = []
    for lane in range(2):
        lane_root = OUT / f'lane{lane}'
        selection = lane_root / 'select.txt'
        selection.write_text('\n'.join(lane_cases(lane)) + '\n')
        command = [str(PYTHON), '-u', str(CODE / 'scripts/follow_swebench_official_predictions.py'),
                   '--predictions', str(lane_root / 'generation/predictions.jsonl'),
                   '--select', str(selection),
                   '--dataset', 'princeton-nlp/SWE-bench_Verified',
                   '--eval-root', str(lane_root / 'official_eval'),
                   '--run-id-prefix', f'gptoss20b_verified_mini50_l2_repair_lane{lane}_20260923',
                   '--poll-seconds', '30', '--exit-when-complete',
                   '--docker-profile-order', 'newdisk1,emergency,prewarmed']
        children.append(launch_logged(command, lane_root / 'official_eval.log', env))
    return children


def wait_children(children: list[subprocess.Popen], stage: str) -> None:
    while True:
        if STOP.exists():
            raise RuntimeError('STOP requested; children require manual inspection')
        codes = [child.poll() for child in children]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError(f'{stage} child failed, exit codes={codes}')
        status(stage, pids=[child.pid for child in children], exit_codes=codes)
        if all(code == 0 for code in codes):
            return
        time.sleep(60)


def summarize() -> None:
    ids = set(REPAIR_IDS.read_text().split())
    statuses = {}
    for lane in range(2):
        for path in (OUT / f'lane{lane}/official_eval').glob('*/status.json'):
            try:
                item = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            case = item.get('instance_id')
            if case in ids and item.get('status') in ('resolved', 'unresolved'):
                statuses[case] = item['status']
    if set(statuses) != ids:
        raise RuntimeError(f'official eval missing {len(ids - set(statuses))} repair case(s)')
    baseline_root = DATA / 'mica_frozen_act_gptoss20b_20260910/gptoss20b/swe_verified/initial_eval'
    baseline = {}
    for path in baseline_root.glob('*/status.json'):
        item = json.loads(path.read_text())
        if item.get('instance_id') in ids:
            baseline[item['instance_id']] = item.get('status')
    if set(baseline) != ids:
        raise RuntimeError('baseline comparison incomplete')
    previous = {}
    for path in OLD.glob('dual_lane*/official_eval/*/status.json'):
        try:
            item = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        case = item.get('instance_id')
        if case in ids and item.get('status') in ('resolved', 'unresolved'):
            previous[case] = item['status']
    if set(previous) != ids:
        raise RuntimeError('old L2 paired comparison incomplete')
    latest_rows = {}
    for lane in range(2):
        result_file = OUT / f'lane{lane}/generation/results.jsonl'
        for line in result_file.read_text(errors='replace').splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if item.get('task_id') in ids:
                latest_rows[item['task_id']] = item
    if set(latest_rows) != ids:
        raise RuntimeError('repair generation ledger incomplete')
    interventions = [step for row in latest_rows.values()
                     for step in row.get('l2_interventions') or []
                     if step.get('gate_action') == 'intervene_current_step']
    pairs = {f'{old}->{new}': sum(baseline[case] == old and statuses[case] == new for case in ids)
             for old in ('resolved', 'unresolved') for new in ('resolved', 'unresolved')}
    prior_pairs = {f'{old}->{new}': sum(previous[case] == old and statuses[case] == new for case in ids)
                   for old in ('resolved', 'unresolved') for new in ('resolved', 'unresolved')}
    results = {'scope': 'repair_subset_only_not_prospective_all_test',
               'method': 'L2 current-step v3; checkpoint/terminal compatibility repair',
               'subset_count': len(ids), 'official_resolved': sum(v == 'resolved' for v in statuses.values()),
               'baseline_subset_resolved': sum(v == 'resolved' for v in baseline.values()),
               'old_broken_l2_subset_resolved': sum(v == 'resolved' for v in previous.values()),
               'baseline_to_repair_transitions': pairs,
               'old_broken_l2_to_repair_transitions': prior_pairs,
               'strong_interventions': len(interventions),
               'corrected_action_executed': sum(step.get('corrected_action_executed') is True
                                                for step in interventions),
               'current_step_reexecution_success': sum(step.get('current_step_reexecution_success') is True
                                                       for step in interventions),
               'case_status': statuses,
               'frozen_select_sha256': hashlib.sha256(FULL_SELECT.read_bytes()).hexdigest(),
               'repair_ids_sha256': hashlib.sha256(REPAIR_IDS.read_bytes()).hexdigest()}
    (OUT / 'repair_subset_official_summary.json').write_text(json.dumps(results, indent=2, sort_keys=True) + '\n')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    full = FULL_SELECT.read_text().split()
    repair = REPAIR_IDS.read_text().split()
    if len(full) != 50 or len(repair) != 25 or len(set(repair)) != 25 or not set(repair) <= set(full):
        raise RuntimeError('frozen full/select repair membership invalid')
    status('waiting_for_owned_gpu_work', repair_cases=len(repair), gpu_plan='act:0,1; MI:4')
    while True:
        if STOP.exists():
            raise RuntimeError('STOP requested')
        pending = {}
        for model in ('gptoss20b', 'qwen35_4b'):
            complete, missing = completed_adamast(model)
            pids = generation_pids(model)
            pending[model] = {'remaining_cases': len(missing), 'generation_pids': pids}
            if not complete and not pids:
                raise RuntimeError(f'{model} generation stopped with {len(missing)} missing cases')
        status('waiting_for_owned_gpu_work', **pending)
        if all(item['remaining_cases'] == 0 and not item['generation_pids']
               for item in pending.values()):
            break
        time.sleep(60)
    if not service_ready(18010) or not service_ready(18011):
        raise RuntimeError('GPTOSS Act endpoints unavailable')
    # Only release the exact service whose completed generation has no users.
    if gpu_processes(4):
        release_finished_qwen4b_service()
    launch_hook()
    if not all(service_ready(port) for port in (18010, 18011)) or not hook_ready():
        raise RuntimeError('Act/MI services failed ready check')
    env = runtime_environment()
    status('running_repair_generation')
    wait_children(launch_generation(env), 'running_repair_generation')
    status('running_repair_official_eval')
    wait_children(launch_official_eval(env), 'running_repair_official_eval')
    summarize()
    status('complete', summary=str(OUT / 'repair_subset_official_summary.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('needs_manual_review', error=f'{type(exc).__name__}: {exc}')
        raise
