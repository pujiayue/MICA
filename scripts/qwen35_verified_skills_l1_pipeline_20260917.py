#!/usr/bin/env python3
"""Automatic Qwen3.5-9B Verified dependency -> skills -> new-L1 pipeline."""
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
import urllib.request

ROOT = Path('/new_disk4/jiayue_pu/MICA')
CODE = ROOT / 'code_ready'
PROJECT = ROOT / 'mica_project'
BENCH = ROOT / 'official_benchmarks/sources/openhands-benchmarks'
PY = str(BENCH / '.venv/bin/python')
DATA = Path('/new_disk1/jiayue_pu_data')
TRAINED = DATA / 'mica_skills_training_mini50_20260824/qwen35_9b_train350/swe_verified'
PURE = DATA / 'qwen35_9b_verified_mini50_pure_closure_20260917'
ORIGINAL_PURE = DATA / 'mica_methods_mini50_strict_20260909/qwen35_9b'
FROZEN = DATA / 'mica_frozen_act_qwen35_20260909/qwen35_9b/swe_verified'
EARLIER_PURE_FROZEN = DATA / 'mica_frozen_act_full150_20260906/qwen35_9b/swe_verified_partial149'
BASELINE_TAIL = DATA / 'qwen35_9b_full_baseline_20260801/eval/verified_tail5_20260917'
PIPE = DATA / 'mica_new_verified_mini_matrix_20260917/qwen35_9b'
TRAIN_IDS = CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_train350.txt'
TEST_IDS = CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt'
INCREMENTAL_TRAIN_IDS = TRAINED / 'work/incremental_ready_train_ids_20260918.txt'
TASKS = PROJECT / 'data/swebench_verified_tasks.json'
ZERO = PROJECT / 'data/skills_frozen/empty_zero_20260808'
EXPORT = ROOT / 'openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py'
PORTS = (8022, 8023, 8024, 8025, 8018)
GPU7_TRAIN_PORT = 8026
GPU7_TRAIN_LANES = (10, 11)
METHODS = {'agentracer': ('L1-AgentTracer', 'tracerv2'),
           'llm_judge': ('L1-LLMJudge', 'llm_judge')}
TRAIN_MAX_METHOD_ATTEMPTS = 1
TRAIN_MAX_INFRA_ATTEMPTS = 2
TRAIN_QUEUE_POLICY = 'bounded_terminal_outcomes_v1_20260919'


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def rows(path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(errors='replace').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task = str(row.get('task_id') or '')
            if task:
                result[task] = row
    return result


def infrastructure(row: dict) -> bool:
    return bool(row.get('ca_analysis_failed')) or str(row.get('final_failure_reason') or '').lower() == 'infrastructure' or any(
        str(item.get('reflection_reason') or '').lower() == 'infrastructure'
        for item in row.get('rounds') or [] if isinstance(item, dict))


def environment(profile: str) -> dict[str, str]:
    env = dict(os.environ, MICA_DOCKER_PROFILE=profile)
    env.pop('MICA_DATASET_DOCKER_HOST', None)
    env.pop('MICA_DATASET_XDG_RUNTIME_DIR', None)
    raw = subprocess.check_output(['bash', '-c', 'source "$1" >/dev/null; env -0',
        'bash', str(PROJECT / 'scripts/mica_runtime_env_20260814.sh')], env=env)
    env = dict(item.decode().split('=', 1) for item in raw.split(b'\0') if b'=' in item)
    env.update({
        'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'PIP_NO_INDEX': '1', 'UV_OFFLINE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'true',
        'MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE': '1', 'MICA_BUILDKIT_ONLY': '1',
        'MICA_BUILDKIT_VALIDATION': '1', 'MICA_OFFICIAL_TESTSPEC_VALIDATION': '1',
        'MICA_PARALLEL_MI_PROBES': '1', 'MICA_DOCKER_WORKSPACE_ATTEMPTS': '6',
        'MICA_FAISS_PYTHON': '/new_disk4/jiayue_pu/miniconda3/bin/python',
        'MICA_FORCE_EXTERNAL_FAISS': '1', 'PAGER': 'cat', 'GIT_PAGER': 'cat',
        'SYSTEMD_PAGER': 'cat',
    })
    return env


def route(task: str) -> tuple[str, dict[str, str]]:
    repo, issue = task.lower().split('__', 1)
    images = (
        f'xingyaoww/sweb.eval.x86_64.{repo}_s_{issue}:latest',
        f'docker.m.daocloud.io/xingyaoww/sweb.eval.x86_64.{repo}_s_{issue}:latest',
        f'xingyaoww/sweb.eval.x86_64.{repo}_1776_{issue}:latest',
        f'swebench/sweb.eval.x86_64.{repo}_1776_{issue}:latest',
        f'ghcr.io/openhands/eval-agent-server:43376f1-7645fe5-sweb.eval.x86_64.{repo}_1776_{issue}-source-minimal',
        f'ghcr.io/openhands/eval-agent-server:43376f1-sweb.eval.x86_64.{repo}_1776_{issue}-source-minimal')
    # The sphinx-10435 L1-LLMJudge terminal session has twice stalled on the
    # emergency_sda daemon while invoking TeX binaries.  The same audited
    # official image is already available on newdisk1; prefer only that daemon
    # for this case, leaving model, locator, feedback and redo settings intact.
    profiles = (('newdisk1', 'emergency_sda', 'prewarmed')
                if task == 'sphinx-doc__sphinx-10435'
                else ('emergency_sda', 'newdisk1', 'prewarmed'))
    for profile in profiles:
        env = environment(profile)
        for image in images:
            try:
                check = subprocess.run(['docker', 'image', 'inspect', image], env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
            except subprocess.TimeoutExpired:
                continue
            if check.returncode == 0:
                return profile, env
    raise RuntimeError('no audited official image: ' + task)


def model_ready(port: int) -> bool:
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models',
        headers={'Authorization': 'Bearer token-mica'})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return 'Qwen3.5-9B' in {row['id'] for row in json.load(response)['data']}
    except Exception:
        return False


def baseline_tail_binary() -> tuple[int, dict[str, str]]:
    statuses = {}
    for path in BASELINE_TAIL.glob('*/status.json'):
        try:
            row = json.loads(path.read_text())
        except Exception:
            continue
        status = row.get('official_status') or row.get('status')
        if status in {'resolved', 'unresolved'}:
            statuses[str(row.get('instance_id'))] = status
    return len(statuses), statuses


def prerequisites() -> dict:
    readiness_path = TRAINED / 'supervision/supervision_readiness.json'
    readiness = json.loads(readiness_path.read_text()) if readiness_path.is_file() else {}
    tail_count, tail_status = baseline_tail_binary()
    pure_status = json.loads((PURE / 'status.json').read_text()) if (PURE / 'status.json').is_file() else {}
    return {'pure_complete': (PURE / '.complete').is_file(),
            'pure_status': pure_status, 'baseline_tail_binary_count': tail_count,
            'baseline_tail_status': tail_status,
            'train_supervision_ready': bool(readiness.get('ready')),
            'train_supervision': readiness}


def prepare_training() -> list[str]:
    work = TRAINED / 'work'
    merged = TRAINED / 'supervision/merged_eval'
    work.mkdir(parents=True, exist_ok=True)
    train = TRAIN_IDS.read_text().split(); test = TEST_IDS.read_text().split()
    if len(train) != 350 or len(test) != 50 or set(train) & set(test):
        raise RuntimeError('invalid frozen train/test split')
    status_counts = {'resolved': 0, 'unresolved': 0}
    for task in train:
        case = merged / task.replace('__', '--', 1)
        row = json.loads((case / 'status.json').read_text())
        status = row.get('official_status') or row.get('status')
        if status not in status_counts or not (case / 'prediction.jsonl').is_file():
            raise RuntimeError(f'invalid training supervision: {task} {status}')
        status_counts[status] += 1
    for status, output, task_file in (
        ('unresolved', work / 'trajectories', work / 'unresolved_tasks.json'),
        ('resolved', work / 'resolved_trajectories', work / 'resolved_tasks.json')):
        output.mkdir(parents=True, exist_ok=True)
        command = [PY, str(EXPORT), '--eval-root', str(merged), '--tasks', str(TASKS),
            '--out-dir', str(output), '--ids-file', str(TRAIN_IDS), '--task-file', str(task_file),
            '--status', status, '--model', 'openai/Qwen3.5-9B']
        subprocess.run(command, check=True)
    unresolved = json.loads((work / 'unresolved_tasks.json').read_text())
    resolved = json.loads((work / 'resolved_tasks.json').read_text())
    if set(unresolved) | set(resolved) != set(train) or set(unresolved) & set(resolved):
        raise RuntimeError('training trajectory coverage mismatch')
    write_json(TRAINED / 'logs/preparation_manifest_20260917.json', {
        'model': 'openai/Qwen3.5-9B', 'train_count': 350, 'test_count': 50,
        'train_test_overlap': 0, 'status_counts': status_counts,
        'unresolved_count': len(unresolved), 'resolved_count': len(resolved),
        'train_ids_sha256': hashlib.sha256(TRAIN_IDS.read_bytes()).hexdigest(),
        'test_ids_sha256': hashlib.sha256(TEST_IDS.read_bytes()).hexdigest()})
    # Seed only baseline-resolved train trajectories.
    sys.path.insert(0, str(CODE))
    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    memory = ContrastiveMemory(str(TRAINED / 'memory'))
    known = {entry.task_id for entry in memory._entries}
    for trajectory in sorted((work / 'resolved_trajectories').glob('*.jsonl')):
        task = trajectory.name.rsplit('_', 1)[0]
        if task in known:
            continue
        memory.add_trajectory(str(trajectory), success=True, provenance={
            'schema_version': 1, 'dataset': 'swe_verified', 'split_role': 'train',
            'branch': 'resolved_baseline', 'task_id': task,
            'source_trajectory_path': str(trajectory),
            'source_trajectory_sha256': hashlib.sha256(trajectory.read_bytes()).hexdigest(),
            'validation_protocol': 'official_instance_image_v1',
            'source_model': 'openai/Qwen3.5-9B'})
        known.add(task)
    (TRAINED / '.train350_preparation_complete').touch()
    return unresolved


def prepare_incremental_training() -> list[str]:
    """Prepare the currently audited train subset without freezing artifacts.

    This intentionally uses the same frozen 350/50 protocol membership, but it
    exports only train cases that already have both an official binary verdict
    and a non-empty Qwen3.5 history.  The ordinary ``prepare_training`` remains
    the only final preparation path and will rebuild the complete 350-case
    union before artifact validation/freezing.
    """
    work = TRAINED / 'work'
    merged = TRAINED / 'supervision/merged_eval'
    work.mkdir(parents=True, exist_ok=True)
    train = TRAIN_IDS.read_text().split(); test = TEST_IDS.read_text().split()
    if len(train) != 350 or len(test) != 50 or set(train) & set(test):
        raise RuntimeError('invalid frozen train/test split')
    active = []
    status_counts = {'resolved': 0, 'unresolved': 0}
    for task in train:
        case = merged / task.replace('__', '--', 1)
        status_path = case / 'status.json'
        prediction_path = case / 'prediction.jsonl'
        if not status_path.is_file() or not prediction_path.is_file():
            continue
        try:
            status_row = json.loads(status_path.read_text())
            prediction = next(
                (json.loads(line) for line in prediction_path.read_text(errors='replace').splitlines()
                 if line.strip()),
                {},
            )
        except (OSError, json.JSONDecodeError):
            continue
        status = status_row.get('official_status') or status_row.get('status')
        row_id = str(prediction.get('instance_id') or prediction.get('task_id') or task)
        if status not in status_counts or row_id != task:
            continue
        if not isinstance(prediction.get('history'), list) or not prediction['history']:
            continue
        active.append(task); status_counts[status] += 1
    if len(active) < 300:
        raise RuntimeError(f'refusing undersized incremental preparation: {len(active)}/350')
    temporary_ids = INCREMENTAL_TRAIN_IDS.with_name(
        INCREMENTAL_TRAIN_IDS.name + f'.tmp.{os.getpid()}'
    )
    temporary_ids.write_text(''.join(task + '\n' for task in active))
    os.replace(temporary_ids, INCREMENTAL_TRAIN_IDS)
    for status, output, task_file in (
        ('unresolved', work / 'trajectories', work / 'unresolved_tasks.json'),
        ('resolved', work / 'resolved_trajectories', work / 'resolved_tasks.json')):
        output.mkdir(parents=True, exist_ok=True)
        command = [PY, str(EXPORT), '--eval-root', str(merged), '--tasks', str(TASKS),
            '--out-dir', str(output), '--ids-file', str(INCREMENTAL_TRAIN_IDS),
            '--task-file', str(task_file), '--status', status,
            '--model', 'openai/Qwen3.5-9B']
        subprocess.run(command, check=True)
    unresolved = json.loads((work / 'unresolved_tasks.json').read_text())
    resolved = json.loads((work / 'resolved_tasks.json').read_text())
    if set(unresolved) | set(resolved) != set(active) or set(unresolved) & set(resolved):
        raise RuntimeError('incremental training trajectory coverage mismatch')
    # Seed baseline-resolved train trajectories exactly as in the final path.
    sys.path.insert(0, str(CODE))
    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    memory = ContrastiveMemory(str(TRAINED / 'memory'))
    known = {entry.task_id for entry in memory._entries}
    for trajectory in sorted((work / 'resolved_trajectories').glob('*.jsonl')):
        task = trajectory.name.rsplit('_', 1)[0]
        if task not in set(active) or task in known:
            continue
        memory.add_trajectory(str(trajectory), success=True, provenance={
            'schema_version': 1, 'dataset': 'swe_verified', 'split_role': 'train',
            'branch': 'resolved_baseline', 'task_id': task,
            'source_trajectory_path': str(trajectory),
            'source_trajectory_sha256': hashlib.sha256(trajectory.read_bytes()).hexdigest(),
            'validation_protocol': 'official_instance_image_v1',
            'source_model': 'openai/Qwen3.5-9B'})
        known.add(task)
    pending = [task for task in train if task not in set(active)]
    write_json(TRAINED / 'logs/incremental_preparation_20260918.json', {
        'schema_version': 1,
        'status': 'incremental_not_frozen',
        'source_model': 'openai/Qwen3.5-9B',
        'frozen_protocol_train_count': 350,
        'active_train_count': len(active),
        'pending_train_count': len(pending),
        'pending_train_ids': pending,
        'test_count': 50,
        'train_test_overlap': 0,
        'status_counts': status_counts,
        'unresolved_count': len(unresolved),
        'resolved_count': len(resolved),
        'active_ids_sha256': hashlib.sha256(INCREMENTAL_TRAIN_IDS.read_bytes()).hexdigest(),
        'final_freeze_allowed': False,
        'final_prepare_rebuild_required': True,
        'updated_at': time.time(),
    })
    return unresolved


def descendants(pid: int) -> set[int]:
    found = {pid}; changed = True
    while changed:
        changed = False
        output = subprocess.run(['ps', '-eo', 'pid=,ppid='], capture_output=True, text=True).stdout
        for line in output.splitlines():
            child, parent = map(int, line.split())
            if parent in found and child not in found:
                found.add(child); changed = True
    return found


def ensure_qwen35_probe() -> None:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8012/health', timeout=3) as response:
            row = json.load(response)
            if row.get('model') == 'Qwen3.5-9B' and row.get('evidence') == 'direct_model_internal':
                return
    except Exception:
        pass
    pid_path = Path('/var/tmp/jiayue_pu_mica_runtime/qwen35_9b_verified_20260917/gpu5.pid')
    if pid_path.is_file():
        pid = int(pid_path.read_text())
        cmdline = Path(f'/proc/{pid}/cmdline')
        if cmdline.is_file():
            command = cmdline.read_bytes().replace(b'\0', b' ').decode(errors='replace')
            if 'Qwen3.5-9B' not in command or '--port 8019' not in command:
                raise RuntimeError('refusing to stop an unowned GPU5 process')
            owned = descendants(pid)
            for target in sorted(owned, reverse=True):
                try: os.kill(target, signal.SIGTERM)
                except ProcessLookupError: pass
            time.sleep(10)
            for target in sorted(owned, reverse=True):
                try: os.kill(target, signal.SIGKILL)
                except ProcessLookupError: pass
    log = PIPE / 'runtime/qwen35_probe_gpu5_8012.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    # The host user-site currently contains an older pydantic-core that can
    # shadow this micromamba environment and crash vLLM during import.  Keep
    # the probe hermetic so the environment's matching pydantic/core pair is
    # always used.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='5', PYTHONNOUSERSITE='1')
    command = ['/new_disk1/xinyan/micromamba/envs/qwen36/bin/python3',
        str(PROJECT / 'scripts/hookllm_server.py'), '--mode', 'combined', '--port', '8012',
        '--model-path', '/new_disk1/jiayue_pu_data/models/Qwen/Qwen3.5-9B',
        '--health-model-id', 'Qwen3.5-9B', '--attention-config',
        str(ROOT / 'vLLM-Hook/model_configs/attention_tracker/Qwen3.5-9B.json'),
        '--gpu-memory-utilization', '0.90', '--max-model-len', '4096']
    with log.open('a') as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
    (PIPE / 'runtime/qwen35_probe_gpu5_8012.pid').write_text(str(process.pid) + '\n')
    for _ in range(120):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8012/health', timeout=4) as response:
                row = json.load(response)
                if row.get('model') == 'Qwen3.5-9B' and row.get('evidence') == 'direct_model_internal':
                    return
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError('Qwen3.5 probe server failed to become ready')


def config(port: int, purpose: str) -> Path:
    source = PROJECT / 'experiments/final_3layer/config_ca_qwen35_local_gpu2_8024.yaml'
    output = PIPE / 'runtime' / f'qwen35_{purpose}_{port}.yaml'
    text = source.read_text().replace('127.0.0.1:8024', f'127.0.0.1:{port}')
    old = 'probes:\n  enabled: false\n'
    new = ('probes:\n  enabled: true\n'
           '  attn_hook_server_url: http://127.0.0.1:8012\n'
           '  hs_hook_server_url: http://127.0.0.1:8012\n')
    if old not in text:
        raise RuntimeError('unexpected probes block')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text.replace(old, new))
    return output


def train_tasks() -> list[str]:
    return json.loads((TRAINED / 'work/unresolved_tasks.json').read_text())


def valid_training(row: dict | None) -> bool:
    # A validated recovery is eligible even if it succeeded before GT was
    # applied.  GT is requested directly by this runner, but it is not a
    # prerequisite for a successful training skill source.
    return bool(row and row.get('final_success') is True
        and row.get('rounds') and not infrastructure(row)
        and row.get('validation_protocol') == 'official_testspec_buildkit_v2')


def training_attempts(job: Path) -> list[Path]:
    return sorted(job.glob('attempt-*'), key=lambda path: path.name)


def training_attempt_result(task: str, attempt: Path) -> dict | None:
    return rows(attempt / 'generation/results.jsonl').get(task)


def terminal_training_result(task: str, row: dict | None, reason: str) -> dict:
    # Never turn an invalid/partial success into a formal recovery.  Preserve
    # the original per-attempt result file and make the queue verdict explicit.
    result = dict(row or {})
    result.update(task_id=task, final_success=False,
        final_failure_reason=reason, queue_terminal_failure=True,
        queue_policy=TRAIN_QUEUE_POLICY)
    result.setdefault('validation_protocol', 'official_testspec_buildkit_v2')
    result.setdefault('rounds', [])
    return result


def complete_training_job(task: str, job: Path, *, outcome: str,
                          result: dict, attempt: Path, attempt_count: int,
                          reason: str = '', lane: int | None = None,
                          port: int | None = None, profile: str | None = None) -> None:
    if (job / 'complete.json').is_file():
        return
    write_json(job / 'complete.json', {
        'schema_version': 2, 'queue_policy': TRAIN_QUEUE_POLICY,
        'task_id': task, 'outcome': outcome, 'reason': reason,
        'lane': lane, 'port': port, 'profile': profile,
        'attempt_count': attempt_count, 'source_attempt': str(attempt),
        'result': result, 'completed_at': time.time(),
    })


def reconcile_training_job_locked(task: str, job: Path, *,
                                  lane: int | None = None,
                                  port: int | None = None,
                                  profile: str | None = None) -> str:
    """Close a historical job without changing or deleting its attempts.

    The caller holds claim.lock.  A failed complete.json is intentionally
    compatible with already-running legacy workers, which check that marker
    before launching another attempt.  The actual recovery outcome lives in
    its result.final_success and the explicit outcome field.
    """
    complete = job / 'complete.json'
    if complete.is_file():
        return 'complete'
    attempts = training_attempts(job)
    if not attempts:
        return 'pending'
    results = [(attempt, training_attempt_result(task, attempt)) for attempt in attempts]
    successes = [(attempt, row) for attempt, row in results if valid_training(row)]
    if successes:
        attempt, row = successes[-1]
        complete_training_job(task, job, outcome='recovered', result=row,
            attempt=attempt, attempt_count=len(attempts),
            lane=lane, port=port, profile=profile)
        return 'recovered'
    method_failures = [
        (attempt, row) for attempt, row in results
        if row and row.get('final_success') is False and not infrastructure(row)
    ]
    if len(method_failures) >= TRAIN_MAX_METHOD_ATTEMPTS:
        attempt, row = method_failures[-1]
        reason = str(row.get('final_failure_reason') or 'capability')
        complete_training_job(task, job, outcome='terminal_failure',
            result=terminal_training_result(task, row, reason),
            attempt=attempt, attempt_count=len(attempts), reason=reason,
            lane=lane, port=port, profile=profile)
        return 'terminal_failure'
    if len(attempts) >= TRAIN_MAX_INFRA_ATTEMPTS:
        attempt, row = results[-1]
        complete_training_job(task, job, outcome='terminal_failure',
            result=terminal_training_result(task, row, 'infrastructure'),
            attempt=attempt, attempt_count=len(attempts), reason='infrastructure',
            lane=lane, port=port, profile=profile)
        return 'terminal_failure'
    return 'retryable'


def reconcile_training_queue_once() -> dict:
    tasks = train_tasks()
    root = TRAINED / 'training_jobs_20260917'
    claimed = 0
    for task in tasks:
        job = root / task
        if not job.is_dir() or (job / 'complete.json').is_file():
            continue
        with (job / 'claim.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                claimed += 1
                continue
            reconcile_training_job_locked(task, job)
    processed = recovered = terminal_failed = attempted = attempt_count = 0
    failure_reasons: dict[str, int] = {}
    for task in tasks:
        job = root / task
        attempts = training_attempts(job)
        attempt_count += len(attempts)
        attempted += bool(attempts)
        complete = job / 'complete.json'
        if not complete.is_file():
            continue
        processed += 1
        payload = json.loads(complete.read_text())
        if payload.get('result', {}).get('final_success') is True:
            recovered += 1
        else:
            terminal_failed += 1
            reason = str(payload.get('reason') or
                payload.get('result', {}).get('final_failure_reason') or 'unknown')
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
    status = {
        'schema_version': 1, 'policy': TRAIN_QUEUE_POLICY,
        'target': len(tasks), 'processed': processed, 'recovered': recovered,
        'terminal_failed': terminal_failed, 'pending': len(tasks) - processed,
        'unique_attempted': attempted, 'attempt_count': attempt_count,
        'claimed_in_progress': claimed, 'failure_reasons': failure_reasons,
        'max_method_attempts': TRAIN_MAX_METHOD_ATTEMPTS,
        'max_infrastructure_attempts': TRAIN_MAX_INFRA_ATTEMPTS,
        'updated_at': time.time(),
    }
    write_json(PIPE / 'train_queue_status.json', status)
    return status


def reconcile_training_queue_loop() -> None:
    while True:
        status = reconcile_training_queue_once()
        if status['processed'] == status['target'] or (PIPE / 'PAUSE').exists():
            return
        time.sleep(20)


def train_worker(lane: int, *, port_override: int | None = None) -> None:
    port = port_override if port_override is not None else PORTS[lane % len(PORTS)]
    tasks = train_tasks(); tasks = tasks[lane:] + tasks[:lane]
    # Never spend another pass on a prior failure while unseen train cases
    # remain.  claim.lock still serializes workers across both old/new pools.
    tasks.sort(key=lambda task: bool(training_attempts(
        TRAINED / 'training_jobs_20260917' / task)))
    for task in tasks:
        if (PIPE / 'PAUSE').exists(): return
        job = TRAINED / 'training_jobs_20260917' / task
        job.mkdir(parents=True, exist_ok=True)
        if (job / 'complete.json').is_file(): continue
        with (job / 'claim.lock').open('a') as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: continue
            if reconcile_training_job_locked(task, job) in {
                'complete', 'recovered', 'terminal_failure'}:
                continue
            retry = job / 'retry.json'
            if retry.is_file() and json.loads(retry.read_text()).get('retry_after', 0) > time.time(): continue
            attempt = job / f'attempt-{time.time_ns()}'; attempt.mkdir()
            select = attempt / 'select.json'; write_json(select, [task])
            profile = None
            try:
                profile, env = route(task)
                env['MICA_PROTOCOL_REVISION'] = 'qwen35_verified_train350_direct_gt_v2_20260917'
                command = [PY, '-u', str(CODE / 'scripts/run_ca_rewind_loop.py'),
                    '--config', str(config(port, 'train')), '--traj-dir', str(TRAINED / 'work/trajectories'),
                    '--task-file', str(select), '--task-metadata', str(TASKS),
                    '--skills-dir', str(TRAINED / 'skills'), '--memory-dir', str(TRAINED / 'memory'),
                    '--library', str(ZERO / 'library.json'), '--training-mode',
                    '--ground-truth-assisted-training-retry', '--ground-truth-direct-training',
                    '--ground-truth-field', 'patch', '--ground-truth-source',
                    'swebench_reference_solution_patch_train_only', '--max-rounds', '3',
                    '--act-max-iterations', '500', '--locator', 'multi_candidate_mi',
                    '--output-dir', str(attempt / 'generation'), '--rewind-output-dir', str(attempt / 'rewind'),
                    '--training-ids', str(TRAIN_IDS), '--forbidden-test-ids', str(TEST_IDS),
                    '--validation-protocol', 'official_testspec_buildkit_v2',
                    '--exp-tag', f'qwen35-verified-train350-direct-gt-lane{lane}-20260917']
                write_json(attempt / 'command.json', command)
                with (attempt / 'worker.log').open('w') as log:
                    subprocess.run(command, env=env, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, check=False)
                row = rows(attempt / 'generation/results.jsonl').get(task)
                verdict = reconcile_training_job_locked(task, job,
                    lane=lane, port=port, profile=profile)
                if verdict in {'recovered', 'terminal_failure'}:
                    retry.unlink(missing_ok=True)
                else:
                    raise RuntimeError('training attempt requires bounded infrastructure retry')
            except Exception as exc:
                verdict = reconcile_training_job_locked(task, job,
                    lane=lane, port=port, profile=profile)
                if verdict in {'recovered', 'terminal_failure'}:
                    retry.unlink(missing_ok=True)
                else:
                    write_json(retry, {'error': str(exc), 'attempt': str(attempt),
                        'retry_after': time.time() + 300, 'updated_at': time.time()})


def launch_workers(mode: str, count: int, complete) -> None:
    handles = {}
    while not complete():
        for lane in range(count):
            if lane not in handles or handles[lane].poll() is not None:
                log = PIPE / f'{mode}_lane{lane}.log'; log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('a') as stream:
                    handles[lane] = subprocess.Popen([sys.executable, '-u', __file__,
                        f'--{mode}-worker', str(lane)], stdout=stream, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL)
        write_pipeline_status(stage=mode, workers=handles)
        time.sleep(30)


def supervise_gpu7_training() -> None:
    """Add GPU7 capacity without changing existing lane/port assignments.

    All lanes use the same per-task claim.lock and complete.json protocol.
    The extra workers only run after the dedicated model endpoint is healthy.
    """
    PIPE.mkdir(parents=True, exist_ok=True)
    with (PIPE / 'gpu7_train_supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handles: dict[int, subprocess.Popen] = {}
        while not training_complete() and not (PIPE / 'PAUSE').exists():
            ready = model_ready(GPU7_TRAIN_PORT)
            if ready:
                for lane in GPU7_TRAIN_LANES:
                    if lane not in handles or handles[lane].poll() is not None:
                        log = PIPE / f'train_gpu7_lane{lane}.log'
                        with log.open('a') as stream:
                            handles[lane] = subprocess.Popen(
                                [sys.executable, '-u', __file__,
                                 '--gpu7-train-worker', str(lane)],
                                stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                            )
            write_json(PIPE / 'gpu7_train_status.json', {
                'updated_at': time.time(), 'gpu': 7,
                'port': GPU7_TRAIN_PORT, 'service_ready': ready,
                'queue_complete': training_complete(),
                'workers': {str(lane): {'pid': process.pid,
                    'returncode': process.poll()}
                    for lane, process in handles.items()},
            })
            time.sleep(20)
        write_json(PIPE / 'gpu7_train_status.json', {
            'updated_at': time.time(), 'gpu': 7,
            'port': GPU7_TRAIN_PORT, 'queue_complete': training_complete(),
            'paused': (PIPE / 'PAUSE').exists(),
            'workers': {str(lane): {'pid': process.pid,
                'returncode': process.poll()}
                for lane, process in handles.items()},
        })


def training_complete() -> bool:
    tasks = train_tasks()
    complete = sum((TRAINED / 'training_jobs_20260917' / task / 'complete.json').is_file() for task in tasks)
    return complete == len(tasks)


def finalize_training() -> None:
    tasks = train_tasks(); latest = {}; outcomes = {}
    for task in tasks:
        payload = json.loads((TRAINED / 'training_jobs_20260917' / task / 'complete.json').read_text())
        latest[task] = payload['result']
        outcomes[task] = payload.get('outcome') or (
            'recovered' if payload['result'].get('final_success') is True else 'terminal_failure')
    result_path = TRAINED / 'work/training_results/results.jsonl'
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_name(result_path.name + '.tmp')
    temporary.write_text(''.join(json.dumps(latest[task], ensure_ascii=False) + '\n' for task in sorted(latest)))
    os.replace(temporary, result_path)
    resolved = json.loads((TRAINED / 'work/resolved_tasks.json').read_text())
    skill_files = sorted((TRAINED / 'skills').glob('*/skill.json'))
    manifest = {
        'schema_version': 2, 'protocol_id': 'qwen35_verified_train350_direct_gt_v2_20260917',
        'frozen': True, 'dataset': 'swe_verified', 'source_model': 'openai/Qwen3.5-9B',
        'train_count': 350, 'test_count': 50, 'train_test_overlap': 0,
        'processed_train_cases': 350, 'resolved_memory_cases': len(resolved),
        'eligible_failed_trajectories': len(tasks), 'recorded_failed_cases': len(latest),
        'recovered_cases': sum(bool(row.get('final_success')) for row in latest.values()),
        'terminal_failed_cases': sum(outcome == 'terminal_failure' for outcome in outcomes.values()),
        'queue_policy': TRAIN_QUEUE_POLICY,
        'queue_outcomes': {'recovered': sum(outcome == 'recovered' for outcome in outcomes.values()),
                           'terminal_failure': sum(outcome == 'terminal_failure' for outcome in outcomes.values())},
        'ground_truth_assisted_cases': sum(bool(row.get('ground_truth_assisted')) for row in latest.values()),
        'ground_truth_assisted_recovery_cases': sum(bool(row.get('ground_truth_assisted')) and
            bool(row.get('final_success')) for row in latest.values()),
        'ground_truth_direct_cases': sum(bool(row.get('ground_truth_assisted')) and not row.get('ground_truth_prior_result_sha256') for row in latest.values()),
        'ca_missing_trajectory_ids': [], 'infrastructure_retry_ids': [],
        'unrecovered_without_ground_truth_ids': [], 'test_trajectory_count': 0,
        'analysis_skill_count': sum(path.parent.name != 'skill_feedback_summary' for path in skill_files),
        'feedback_summary_skill_count': sum(path.parent.name == 'skill_feedback_summary' for path in skill_files),
        'commit_rule': 'all train failures receive GT directly; only externally validated recovery successes seed skills/memory',
        'train_id_sha256': hashlib.sha256(TRAIN_IDS.read_bytes()).hexdigest(),
        'test_id_sha256': hashlib.sha256(TEST_IDS.read_bytes()).hexdigest(),
        'strict_artifact_validation': False, 'created_at': time.time()}
    write_json(TRAINED / 'frozen_manifest.json', manifest)
    command = [PY, str(CODE / 'scripts/validate_frozen_skills_artifact.py'),
        '--root', str(TRAINED), '--dataset', 'swe_verified', '--train-ids', str(TRAIN_IDS),
        '--test-ids', str(TEST_IDS), '--resolved-tasks', str(TRAINED / 'work/resolved_tasks.json'),
        '--unresolved-tasks', str(TRAINED / 'work/unresolved_tasks.json'), '--results', str(result_path),
        '--quarantine-root', str(DATA / 'mica_skills_artifact_quarantine_20260917'),
        '--repair', '--update-manifest']
    log = TRAINED / 'logs/freeze_validation_20260917.log'; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    calibration_dir = TRAINED / 'l2_calibration'; calibration_dir.mkdir(exist_ok=True)
    observations = calibration_dir / 'candidate_entropy_train.jsonl'
    threshold = calibration_dir / 'frozen_entropy_threshold.json'
    subprocess.run([PY, str(PROJECT / 'scripts/extract_l2_entropy_calibration_observations.py'),
        '--results', str(result_path), '--train-ids', str(TRAIN_IDS), '--output', str(observations)], check=True)
    subprocess.run([PY, str(PROJECT / 'scripts/calibrate_l2_entropy_threshold.py'),
        '--observations', str(observations), '--train-ids', str(TRAIN_IDS), '--output', str(threshold)], check=True)
    value = float(json.loads(threshold.read_text())['threshold'])
    calibration = PIPE / 'artifacts/gate/qwen35_swe_verified_l1_feedback_train.json'
    write_json(calibration, {'schema_version': 1, 'purpose': 'new_L1_act_feedback_summary_only',
        'model': 'Qwen3.5-9B', 'dataset': 'swe_verified', 'frozen': True,
        'calibration_split': 'train', 'heldout_test_observation_count': 0,
        'phase_thresholds': {phase: {'entropy_threshold': value} for phase in ('explore', 'edit', 'test')},
        'selection_rule': 'train-only Qwen3.5-9B Verified calibration',
        'source_artifact': str(threshold), 'source_observations': str(observations),
        'source_observations_sha256': hashlib.sha256(observations.read_bytes()).hexdigest(),
        'notes': 'MI/skills guide redo only and cannot change the frozen pure-method localization.'})
    manifest = json.loads((TRAINED / 'frozen_manifest.json').read_text())
    if not manifest.get('strict_artifact_validation'):
        raise RuntimeError('skills artifact validator did not certify strict artifact validation')
    (TRAINED / '.skills_training_complete').touch()


def merge_localizations() -> dict[str, Path]:
    output = PURE / 'merged_localization'; output.mkdir(parents=True, exist_ok=True)
    ledgers = {}
    for method in METHODS:
        merged = rows(ORIGINAL_PURE / method / 'swe_verified/recovery/generation/results.jsonl')
        for path in (PURE / 'jobs' / method).glob('*/complete.json'):
            payload = json.loads(path.read_text()); row = payload['generation_result']; merged[row['task_id']] = row
        if len(merged) != 34 or any(infrastructure(row) for row in merged.values()):
            raise RuntimeError(f'incomplete pure localization ledger: {method}')
        path = output / f'{method}.jsonl'
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(''.join(json.dumps(merged[task], ensure_ascii=False) + '\n' for task in sorted(merged)))
        os.replace(temporary, path); ledgers[method] = path
    return ledgers


def prepare_l1_paired_trajectories() -> None:
    """Pair each L1 replay with the exact Act trajectory used by its pure arm.

    Historical pure-method rows include two independently frozen Qwen3.5-9B
    trajectory cohorts.  Their step IDs are not interchangeable.  Keep the
    cached locator diagnosis immutable and select the original trajectory by
    trajectory ID, checking that its diagnosed step exists before linking it.
    """
    tasks = json.loads((FROZEN / 'unresolved.json').read_text())
    if len(tasks) != 34 or len(set(tasks)) != 34:
        raise RuntimeError('expected 34 distinct Verified-mini baseline failures')
    output_root = PIPE / 'l1_paired_trajectories'
    output_root.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        ledger = PURE / 'merged_localization' / f'{method}.jsonl'
        localization = rows(ledger)
        if set(localization) != set(tasks):
            raise RuntimeError(f'{method}: localization/test task mismatch')
        destination = output_root / method
        destination.mkdir(exist_ok=True)
        selected: dict[str, dict] = {}
        expected_links: set[str] = set()
        for task in tasks:
            row = localization[task]
            trajectory_id = str(row.get('trajectory_id') or '')
            rounds = row.get('rounds') or []
            error_step_id = str((rounds[0] if rounds else {}).get('error_step_id')
                                or row.get('error_step_id') or '')
            if not trajectory_id or not error_step_id:
                raise RuntimeError(f'{method}/{task}: incomplete cached diagnosis')
            matching: list[tuple[str, Path]] = []
            for cohort, root in (('mini50_20260909', FROZEN),
                                 ('partial149_20260906', EARLIER_PURE_FROZEN)):
                for source in (root / 'trajectories').glob(f'{task}_*.jsonl'):
                    with source.open(encoding='utf-8') as stream:
                        meta = json.loads(next(stream))
                        if (meta.get('record_type') != 'meta'
                                or meta.get('task_id') != task
                                or meta.get('trajectory_id') != trajectory_id):
                            continue
                        steps = {entry.get('step_id') for line in stream
                                 if (entry := json.loads(line)).get('record_type') == 'step'}
                    if error_step_id not in steps:
                        raise RuntimeError(f'{method}/{task}: cached error step absent')
                    matching.append((cohort, source))
            if len(matching) != 1:
                raise RuntimeError(f'{method}/{task}: expected one exact trajectory, got {len(matching)}')
            cohort, source = matching[0]
            target = destination / source.name
            expected_links.add(target.name)
            if target.is_symlink():
                if target.resolve() != source.resolve():
                    raise RuntimeError(f'{method}/{task}: existing link points elsewhere')
            elif target.exists():
                raise RuntimeError(f'{method}/{task}: refusing to replace existing file')
            else:
                target.symlink_to(source)
            selected[task] = {
                'trajectory_id': trajectory_id,
                'error_step_id': error_step_id,
                'cohort': cohort,
                'source': str(source),
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        unexpected = {path.name for path in destination.glob('*.jsonl')} - expected_links
        if unexpected:
            raise RuntimeError(f'{method}: unexpected trajectories: {sorted(unexpected)}')
        write_json(output_root / f'{method}_manifest.json', {
            'schema_version': 1, 'method': method,
            'selection_rule': 'exact pure-method trajectory_id and round-1 error_step_id',
            'localization_ledger': str(ledger),
            'localization_ledger_sha256': hashlib.sha256(ledger.read_bytes()).hexdigest(),
            'task_count': len(tasks), 'tasks': selected,
        })


def l1_command(method: str, port: int, task_file: Path, out: Path) -> list[str]:
    contract, locator = METHODS[method]
    return [PY, '-u', str(CODE / 'scripts/run_ca_rewind_loop.py'),
        '--config', str(config(port, 'l1')), '--traj-dir', str(PIPE / 'l1_paired_trajectories' / method),
        '--task-file', str(task_file), '--task-metadata', str(TASKS),
        '--skills-dir', str(TRAINED / 'skills'), '--memory-dir', str(TRAINED / 'memory'), '--library', '',
        '--locator', locator, '--method-contract', contract, '--reuse-localizations-from',
        str(PURE / 'merged_localization' / f'{method}.jsonl'), '--mi-calibration',
        str(PIPE / 'artifacts/gate/qwen35_swe_verified_l1_feedback_train.json'),
        '--skill-retrieval-top-k', '3', '--require-faiss-skills', '--freeze-skills',
        '--swebench-only', '--max-rounds', '3', '--act-max-iterations', '500',
        '--rewind-temperature', '1.0', '--output-dir', str(out / 'generation'),
        '--rewind-output-dir', str(out / 'rewind'), '--validation-protocol',
        'official_testspec_buildkit_v2', '--exp-tag', f'qwen35-{method}-verified-mini50-immutable-protected-v2-20260917']


def valid_l1(row: dict | None, method: str, task: str) -> bool:
    if not row or row.get('task_id') != task or row.get('method_id') != METHODS[method][0]: return False
    policy = ((row.get('redo_evidence_audit') or {}).get('act_feedback_policy') or {})
    return (row.get('localization_reused') is True and bool((row.get('localization_result') or {}).get('trajectory_digest'))
        and row.get('validation_protocol') == 'official_testspec_buildkit_v2'
        and policy.get('name') == 'protected_locator_redo_v2' and policy.get('tail_truncation_forbidden') is True
        and bool(row.get('rounds')) and not infrastructure(row)
        and not any(str(item.get('ca_feedback') or '').rsplit('4. Redo and verification [PRESERVE]\n', 1)[-1].strip().lower()
                    in {'', 'null', 'none', 'nil', 'n/a', 'undefined', '"null"', '"none"'} for item in row.get('rounds') or []))


def l1_jobs() -> list[tuple[str, str]]:
    tasks = json.loads((FROZEN / 'unresolved.json').read_text())
    if len(tasks) != 34: raise RuntimeError('expected 34 baseline-unresolved mini50 cases')
    return [(method, task) for task in tasks for method in METHODS]


def l1_worker(lane: int, *, port_override: int | None = None) -> None:
    port = port_override if port_override is not None else PORTS[lane % len(PORTS)]
    # A completed lane may be handed to another model while GPU7 finishes the
    # final case. Never send a Qwen3.5-9B recovery to a repurposed endpoint.
    if not model_ready(port):
        return
    jobs = l1_jobs(); jobs = jobs[lane:] + jobs[:lane]
    for method, task in jobs:
        if (PIPE / 'PAUSE').exists(): return
        job = PIPE / 'l1_jobs' / method / task; job.mkdir(parents=True, exist_ok=True)
        if (job / 'complete.json').is_file(): continue
        if not model_ready(port):
            return
        with (job / 'claim.lock').open('a') as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: continue
            if (job / 'complete.json').is_file(): continue
            retry = job / 'retry.json'
            if retry.is_file() and json.loads(retry.read_text()).get('retry_after', 0) > time.time(): continue
            attempt = job / f'attempt-{time.time_ns()}'; attempt.mkdir(); select = attempt / 'select.json'; write_json(select, [task])
            try:
                profile, env = route(task); env['MICA_PROTOCOL_REVISION'] = 'qwen35_verified_new_L1_immutable_reuse_protected_redo_v2_20260917'
                command = l1_command(method, port, select, attempt); write_json(attempt / 'command.json', command)
                with (attempt / 'worker.log').open('w') as log:
                    subprocess.run(command, env=env, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, check=False)
                row = rows(attempt / 'generation/results.jsonl').get(task)
                if not valid_l1(row, method, task): raise RuntimeError('invalid or infrastructure L1 result')
                write_json(job / 'complete.json', {'method': method, 'task_id': task, 'lane': lane,
                    'port': port, 'profile': profile, 'result': row, 'completed_at': time.time()})
                retry.unlink(missing_ok=True)
            except Exception as exc:
                write_json(retry, {'error': str(exc), 'attempt': str(attempt),
                    'retry_after': time.time() + 300, 'updated_at': time.time()})


def l1_complete() -> bool:
    jobs = l1_jobs()
    return sum((PIPE / 'l1_jobs' / method / task / 'complete.json').is_file() for method, task in jobs) == len(jobs)


def supervise_gpu7_l1() -> None:
    """Share the existing L1 jobs with two extra GPU7 workers under claim.lock."""
    manifest_path = TRAINED / 'frozen_manifest.json'
    if not (TRAINED / '.skills_training_complete').is_file() or not manifest_path.is_file():
        raise RuntimeError('GPU7 L1 requires completed skills training')
    if not json.loads(manifest_path.read_text()).get('strict_artifact_validation'):
        raise RuntimeError('GPU7 L1 requires strictly validated frozen skills')
    if not (PIPE / '.l1_preflight_complete').is_file():
        raise RuntimeError('GPU7 L1 requires paired-localization preflight')
    with (PIPE / 'gpu7_l1_supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handles: dict[int, subprocess.Popen] = {}
        while not l1_complete() and not (PIPE / 'PAUSE').exists():
            ready = model_ready(GPU7_TRAIN_PORT)
            if ready:
                for lane in GPU7_TRAIN_LANES:
                    if lane not in handles or handles[lane].poll() is not None:
                        log = PIPE / f'l1_gpu7_lane{lane}.log'
                        with log.open('a') as stream:
                            handles[lane] = subprocess.Popen(
                                [sys.executable, '-u', __file__,
                                 '--gpu7-l1-worker', str(lane)],
                                stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                            )
            write_json(PIPE / 'gpu7_l1_status.json', {
                'updated_at': time.time(), 'gpu': 7,
                'port': GPU7_TRAIN_PORT, 'service_ready': ready,
                'queue_complete': l1_complete(),
                'workers': {str(lane): {'pid': process.pid,
                    'returncode': process.poll()}
                    for lane, process in handles.items()},
            })
            time.sleep(20)
        write_json(PIPE / 'gpu7_l1_status.json', {
            'updated_at': time.time(), 'gpu': 7,
            'port': GPU7_TRAIN_PORT, 'queue_complete': l1_complete(),
            'paused': (PIPE / 'PAUSE').exists(),
            'workers': {str(lane): {'pid': process.pid,
                'returncode': process.poll()}
                for lane, process in handles.items()},
        })


def preflight_l1() -> None:
    prepare_l1_paired_trajectories()
    for method in METHODS:
        out = PIPE / 'preflight' / method; out.mkdir(parents=True, exist_ok=True)
        command = l1_command(method, PORTS[0], FROZEN / 'unresolved.json', out) + ['--validate-localization-cache-only']
        with (out / 'cache_validation.log').open('w') as log:
            result = subprocess.run(command, env=environment('emergency_sda'), cwd=CODE,
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError(f'localization preflight failed: {method}')
    (PIPE / '.l1_preflight_complete').touch()


def write_pipeline_status(stage: str, workers=None, error: str = '') -> None:
    training_total = len(train_tasks()) if (TRAINED / 'work/unresolved_tasks.json').is_file() else 0
    training_rows = [json.loads(path.read_text()) for path in
        (TRAINED / 'training_jobs_20260917').glob('*/complete.json')]
    training_done = len(training_rows)
    training_recovered = sum(row.get('result', {}).get('final_success') is True for row in training_rows)
    l1 = {}
    for method in METHODS:
        complete = [json.loads(path.read_text()) for path in (PIPE / 'l1_jobs' / method).glob('*/complete.json')]
        recovered = sum(bool(row['result'].get('final_success')) for row in complete)
        l1[method] = {'completed': len(complete), 'target': 34, 'recovered': recovered,
                      'mini50_resolved': 16 + recovered}
    write_json(PIPE / 'status.json', {'updated_at': time.time(), 'stage': stage, 'error': error,
        'prerequisites': prerequisites(), 'skills_training': {
            'completed': training_done, 'processed': training_done,
            'recovered': training_recovered,
            'terminal_failed': training_done - training_recovered,
            'target': training_total,
            'frozen': (TRAINED / '.skills_training_complete').is_file()}, 'l1': l1,
        'workers': {str(k): {'pid': p.pid, 'returncode': p.poll()} for k, p in (workers or {}).items()}})


def supervise() -> None:
    PIPE.mkdir(parents=True, exist_ok=True)
    while True:
        state = prerequisites(); write_pipeline_status('waiting_prerequisites')
        if state['pure_complete'] and state['baseline_tail_binary_count'] == 5 and state['train_supervision_ready']:
            break
        time.sleep(60)
    skills_complete = (TRAINED / '.skills_training_complete').is_file()
    if skills_complete:
        manifest = json.loads((TRAINED / 'frozen_manifest.json').read_text())
        if not manifest.get('strict_artifact_validation'):
            raise RuntimeError('existing frozen skills failed strict validation')
    else:
        prepare_training()
    ensure_qwen35_probe()
    if not skills_complete:
        launch_workers('train', 10, training_complete)
        finalize_training()
    if not (PIPE / '.l1_preflight_complete').is_file():
        merge_localizations()
        preflight_l1()
    if not l1_complete(): launch_workers('l1', 10, l1_complete)
    write_pipeline_status('complete'); (PIPE / '.complete').touch()


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--train-worker': train_worker(int(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--gpu7-train-worker':
        train_worker(int(sys.argv[2]), port_override=GPU7_TRAIN_PORT)
    elif len(sys.argv) == 3 and sys.argv[1] == '--l1-worker': l1_worker(int(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--gpu7-l1-worker':
        l1_worker(int(sys.argv[2]), port_override=GPU7_TRAIN_PORT)
    elif len(sys.argv) == 2 and sys.argv[1] == '--gpu7-train-supervisor':
        supervise_gpu7_training()
    elif len(sys.argv) == 2 and sys.argv[1] == '--gpu7-l1-supervisor':
        supervise_gpu7_l1()
    elif len(sys.argv) == 2 and sys.argv[1] == '--reconcile-train-queue':
        reconcile_training_queue_loop()
    elif len(sys.argv) == 2 and sys.argv[1] == '--prepare-incremental':
        prepare_incremental_training(); ensure_qwen35_probe()
    else:
        with (PIPE / 'supervisor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try: supervise()
            except Exception as exc:
                write_pipeline_status('error', error=repr(exc)); raise
