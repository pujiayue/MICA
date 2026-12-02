#!/usr/bin/env python3
"""Resumeable task-scoped top-k sweep with two case workers per Act replica."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')
CODE = ROOT / 'code'
PY = '/root/data/mica_runtime/venvs/mica-root/bin/python'
FROZEN = ROOT / 'frozen'
SWEEP = os.environ.get('MICA_SENSITIVITY_SWEEP', 'skills')
assert SWEEP in ('skills', 'act_steps')
ARMS = [(arm, level) for level in ((1, 5) if SWEEP == 'skills' else (300, 400))
        for arm in ('agentracer', 'llmjudge')]
STATE_PREFIX = '' if SWEEP == 'skills' else 'act_steps_'
GENERATION_SLOTS = 2
VALIDATION_BACKLOG_PER_GPU = int(os.environ.get('MICA_VALIDATION_BACKLOG_PER_GPU', '12'))
VALIDATION_LANES = int(os.environ.get('MICA_VALIDATION_LANES', '2'))
MIN_FREE_DISK_GIB = 160
MIN_FREE_MEMORY_GIB = 128
assert 0 <= VALIDATION_BACKLOG_PER_GPU <= 32
assert 1 <= VALIDATION_LANES <= 4
ORIGINAL_VALIDATION_LOCK = '/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock'


def validation_lock(gpu):
    lane = gpu % VALIDATION_LANES
    # Lane zero shares the original lock with already-running workers and CPU
    # evaluators. Other lanes are admitted only after a concurrent canary.
    return (ORIGINAL_VALIDATION_LOCK if lane == 0 else
            str(ROOT / 'runtime_locks' / f'validation_lane_{lane}.lock'))


def resource_headroom():
    disk_gib = shutil.disk_usage(ROOT).free / 2**30
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:')) / 2**20
    return {'disk_free_gib': round(disk_gib, 1), 'memory_available_gib': round(available, 1),
            'can_launch': disk_gib >= MIN_FREE_DISK_GIB and available >= MIN_FREE_MEMORY_GIB}


def gpu_request_load(gpu):
    """Read real server occupancy; unknown telemetry must never mean idle."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{8100 + gpu}/metrics', timeout=2) as response:
            metrics = response.read(2**20).decode()
        result = {}
        for name in ('running', 'waiting'):
            values = re.findall(r'^vllm:num_requests_' + name + r'(?:\{[^\n]*\})?\s+([\d.eE+-]+)', metrics, re.M)
            if not values:
                return None
            result[name] = sum(float(value) for value in values)
        return result
    except (OSError, ValueError):
        return None


def waiting_for_validation(pid):
    """A CPU/DinD verification lease must not occupy an inference slot.

    Do not infer this from GPU utilization or a quiet log: inspect the actual
    open lease. No worker is killed, and all round/validation settings stay
    unchanged. The bounded backlog prevents unlimited workspace accumulation.
    """
    try:
        for fd in Path(f'/proc/{pid}/fd').iterdir():
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if 'baseline-docker-runtime.lock' in target or '/validation_lane_' in target:
                return True
        return False
    except (OSError, FileNotFoundError):
        return False


def gpu_has_generation_slot(active, gpu, load=None, idle_seconds=0):
    workers = [child for device, child in active.values() if device == gpu]
    return (
        len(workers) < GENERATION_SLOTS + VALIDATION_BACKLOG_PER_GPU
        and (sum(not waiting_for_validation(child.pid) for child in workers) < GENERATION_SLOTS
             or (load is not None and load['running'] + load['waiting'] == 0 and idle_seconds >= 30))
    )


def cell_name(arm, level):
    return f'{arm}_k{level}' if SWEEP == 'skills' else f'{arm}_steps{level}'


class AdoptedProcess:
    """Observe a task left running during a queue-only configuration restart."""
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        try:
            state = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
            if state != 'Z':
                return None
        except FileNotFoundError:
            pass
        self.returncode = 0
        return self.returncode


def latest_result(directory):
    p = directory / 'generation/results.jsonl'
    rows = []
    if p.is_file():
        for line in p.read_text(errors='replace').splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows[-1] if rows else None


def patch_of(row):
    if not row or row.get('ca_analysis_failed') or row.get('final_failure_reason') in {
        'infrastructure', 'empty_patch_retry_required'
    }:
        return ''
    for rr in reversed(row.get('rounds') or []):
        trajectory = Path(str(rr.get('new_trajectory_path') or ''))
        if not trajectory.is_file():
            continue
        patch = ''
        for line in trajectory.read_text(errors='replace').splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get('record_type') == 'finish':
                patch = str(item.get('final_patch') or '')
        if patch.strip():
            return patch
    return ''


def job_directory(arm, k, case):
    return ROOT / cell_name(arm, k) / 'cases' / case


def attempt_limit(job):
    """A recorded transport repair may admit at most two additional starts.

    The original attempts ledger is never reset. This is not extra Act steps
    or recovery rounds, and it never reruns an already valid completed result.
    """
    marker = job_directory(*job) / 'infrastructure_retry_allowance.json'
    if not marker.is_file():
        return 3
    payload = json.loads(marker.read_text())
    extra = int(payload.get('additional_starts', 0))
    assert payload.get('reason') and 0 <= extra <= 2
    return 3 + extra


def socket_path():
    return next(Path('/var/ebcloud').glob('*/dind/docker.sock'), None)


def launch(arm, k, case, gpu):
    top_k = k if SWEEP == 'skills' else 3
    iterations = 500 if SWEEP == 'skills' else k
    directory = job_directory(arm, k, case)
    directory.mkdir(parents=True, exist_ok=True)
    select = directory / 'task.json'
    select.write_text(json.dumps([case]))
    attempts_path = directory / 'attempts.json'
    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
    attempts.append({'started_at': time.time(), 'gpu': gpu})
    attempts_path.write_text(json.dumps(attempts, indent=2))
    env = os.environ.copy()
    env.update({
        'DOCKER_HOST': f'unix://{socket_path()}', 'DOCKER_API_VERSION': '1.45',
        'MICA_REPO_CACHE': str(ROOT / 'repo_cache'),
        'MICA_AGENT_OCI_RECORD_ROOT': '/root/data/swebench_lite_official_images/.agent_prebuild_oci/records',
        'MICA_AUTO_RESTORE_AGENT_IMAGE': '1', 'MICA_DIRECT_OCI_TESTBED': '1',
        'MICA_DIND_RUNTIME_LOCK': validation_lock(gpu),
        # Data1's new repo_cache path no longer matches the SDK's historical
        # /swebench_repos/image_ auto-guard. Restore the existing 600s guard.
        'MICA_TERMINAL_WORKSPACE_GUARD': '1', 'MICA_TERMINAL_TIMEOUT_CAP_SECONDS': '600',
        'MICA_VALIDATION_TMP': str(ROOT / 'validation_tmp'),
        'MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE': '1', 'MICA_BUILDKIT_ONLY': '1',
        'MICA_BUILDKIT_VALIDATION': '1', 'MICA_OFFICIAL_TESTSPEC_VALIDATION': '1',
        'MICA_PROTOCOL_REVISION': f'gptoss20b_l1_{cell_name(arm, k)}_historical_feedback_20260928',
        'MICA_SKILL_TOPK_SENSITIVITY': '1', 'MICA_PARALLEL_MI_PROBES': '1',
        'MICA_DOCKER_WORKSPACE_ATTEMPTS': '6', 'MICA_DIND_READY_TIMEOUT': '300',
        'MICA_SERVING_PRECISION': 'mxfp4', 'MICA_SERVING_TP_SIZE': '1',
        'MICA_ACT_PHYSICAL_GPUS': str(gpu), 'HF_HUB_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PIP_NO_INDEX': '1',
        'UV_OFFLINE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'true',
        'PAGER': 'cat', 'GIT_PAGER': 'cat', 'SYSTEMD_PAGER': 'cat',
        'TMPDIR': '/root/data1/gs_tmp/workers', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
    })
    docker_guard = ROOT / 'runtime_bin/docker'
    if docker_guard.is_file():
        env['PATH'] = str(docker_guard.parent) + ':' + env.get('PATH', '/usr/bin:/bin')
        env['MICA_VALIDATION_IMAGE_RECHECK'] = '1'
    method = 'L1-AgentTracer' if arm == 'agentracer' else 'L1-LLMJudge'
    command = [PY, str(CODE / 'scripts/run_ca_rewind_loop.py'),
        '--config', str(ROOT / f'configs/gpu{gpu}.yaml'),
        '--traj-dir', str(FROZEN / 'trajectories'), '--swebench-only',
        '--max-rounds', '3', '--act-max-iterations', str(iterations), '--rewind-temperature', '1.0',
        '--output-dir', str(directory / 'generation'), '--rewind-output-dir', str(directory / 'rewind'),
        '--task-file', str(select), '--task-metadata', str(CODE / 'integrations/openhands-benchmarks/swebench_lite_tasks_local.json'),
        '--validation-protocol', 'official_testspec_buildkit_v2',
        '--resume-compatible-validation-protocol', 'official_instance_image_v1',
        '--exp-tag', f'gptoss20b-{cell_name(arm, k)}-test106',
        '--locator', 'tracerv2' if arm == 'agentracer' else 'llm_judge',
        '--method-contract', method, '--reuse-localizations-from', str(FROZEN / f'{arm}.jsonl'),
        '--mi-calibration', str(FROZEN / 'calibration.json'), '--skill-min-similarity', '0.28',
        '--skills-dir', str(FROZEN / 'skills'), '--memory-dir', str(FROZEN / 'memory'),
        '--library', '', '--skill-retrieval-top-k', str(top_k), '--require-faiss-skills', '--freeze-skills']
    transport_marker = directory / 'act_transport_repair.json'
    if transport_marker.is_file():
        repair = json.loads(transport_marker.read_text())
        assert repair.get('revision') == 'act_harmony_http_retry_v1'
        assert repair.get('reason')
        wrapper = Path(__file__).with_name('yingboyun_act_transport_compat.py')
        assert wrapper.is_file(), wrapper
        # Only explicitly admitted transport-repair cases use this wrapper.
        # It runs the original frozen entrypoint with the original arguments.
        command.insert(1, str(wrapper))
        env['MICA_ACT_TRANSPORT_AUDIT'] = str(directory / 'act_transport_audit.jsonl')
    (directory / 'command.json').write_text(json.dumps(command, indent=2))
    with (directory / 'worker.log').open('a') as log:
        child = subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (directory / 'runner.pid').write_text(str(child.pid))
    print(f'LAUNCH sweep={SWEEP} cell={cell_name(arm, k)} case={case} gpu={gpu} pid={child.pid}', flush=True)
    return child


def launch_eval(arm, k, ids):
    directory = ROOT / cell_name(arm, k)
    rows = [latest_result(job_directory(arm, k, case)) for case in ids]
    assert all(patch_of(row) for row in rows)
    model = f'gptoss20b-l1-{cell_name(arm, k)}-test106'
    pred = directory / 'predictions' / model / 'predictions.jsonl'
    pred.parent.mkdir(parents=True, exist_ok=True)
    pred.write_text(''.join(json.dumps({'instance_id': row['task_id'], 'model_name_or_path': model,
                                       'model_patch': patch_of(row)}) + '\n' for row in rows))
    (directory / 'generation').mkdir(exist_ok=True)
    (directory / 'generation/results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    env = os.environ.copy()
    env.update(DOCKER_HOST=f'unix://{socket_path()}', DOCKER_API_VERSION='1.45',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               LITELLM_LOCAL_MODEL_COST_MAP='true', PIP_NO_INDEX='1', UV_OFFLINE='1',
               TMPDIR='/root/data1/gs_tmp/workers')
    command = ['nice', '-n', '10', PY, str(CODE / 'scripts/run_yingboyun_comparison_official_eval.py'),
        '--master-select', str(FROZEN / 'test_unresolved.json'), '--predictions-root', str(directory / 'predictions'),
        '--model', model, '--output-root', str(directory / 'evaluation'),
        '--image-manifest', str(CODE / 'data/swebench_lite_image_manifest.tsv'),
        '--image-root', '/root/data/swebench_lite_official_images',
        '--dataset-json', str(CODE / 'integrations/openhands-benchmarks/swebench_lite_tasks_local.json'),
        '--python', str(CODE / 'integrations/openhands-benchmarks/.venv/bin/python'),
        '--docker-host', f'unix://{socket_path()}', '--transport', 'buildkit',
        '--buildkit-worker', str(CODE / 'scripts/run_yingboyun_lite_buildkit_case.py'),
        '--workers', '1', '--model-workers', '2', '--timeout', '1800',
        '--max-eval-attempts', '3', '--retry-seconds', '30']
    with (directory / 'official_eval.log').open('a') as log:
        child = subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (directory / 'eval.pid').write_text(str(child.pid))
    return child


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / f'{STATE_PREFIX}queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (ROOT / f'{STATE_PREFIX}queue.pid').write_text(str(os.getpid()))
    for name in ('tmp', 'repo_cache'):
        (ROOT / name).mkdir(exist_ok=True)
    Path('/root/data1/gs_tmp/workers').mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    runtime = json.loads((ROOT / 'runtime_manifest.json').read_text())
    for path, expected in runtime['configs'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    for path, expected in protocol['inputs_sha256'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    for path, expected in protocol['code_sha256'].items():
        assert hashlib.sha256((CODE / path).read_bytes()).hexdigest() == expected, path
    ids = json.loads((FROZEN / 'test_unresolved.json').read_text())
    jobs = [(arm, k, ids[(index + offset * 17) % len(ids)])
            for index in range(len(ids)) for offset, (arm, k) in enumerate(ARMS)]
    active, evaluators, evaluated, completed = {}, {}, set(), set()
    idle_since = {}
    previous = ROOT / f'{STATE_PREFIX}progress.json'
    if previous.exists():
        for row in json.loads(previous.read_text()).get('active', []):
            job = (row['arm'], row.get('level', row['top_k']), row['case'])
            if job[:2] not in ARMS:
                continue
            pid = row['pid']
            directory = job_directory(*job)
            if Path(f'/proc/{pid}/cwd').resolve() == directory.resolve():
                child = AdoptedProcess(pid)
                if child.poll() is None:
                    active[job] = (row['gpu'], child)
    while True:
        for job, (gpu, child) in list(active.items()):
            if child.poll() is not None:
                directory = job_directory(*job)
                (directory / 'last_exit.json').write_text(json.dumps({'returncode': child.returncode, 'time': time.time()}))
                active.pop(job)
        for arm_key, child in list(evaluators.items()):
            if child.poll() is not None:
                evaluated.add(arm_key)
                evaluators.pop(arm_key)
        state, failures = {}, []
        for job in jobs:
            if job in completed:
                continue
            if patch_of(latest_result(job_directory(*job))):
                completed.add(job)
            elif job not in active:
                attempts_path = job_directory(*job) / 'attempts.json'
                attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
                if len(attempts) >= attempt_limit(job):
                    # Report exhausted infrastructure retries even when every
                    # GPU window is full and no launch scan happens this tick.
                    failures.append('/'.join(map(str, job)))
        for arm, k in ARMS:
            ready = sum((arm, k, case) in completed for case in ids)
            state[cell_name(arm, k)] = {'valid_generated': ready, 'total': len(ids),
                                   'running': sum(job[:2] == (arm, k) for job in active)}
            summary = ROOT / cell_name(arm, k) / 'evaluation/summary.json'
            if summary.is_file():
                state[cell_name(arm, k)]['official_eval'] = json.loads(summary.read_text())
            if ready == len(ids) and (arm, k) not in evaluated and (arm, k) not in evaluators and len(evaluators) < 2:
                evaluators[(arm, k)] = launch_eval(arm, k, ids)
        services_path = ROOT / 'services/status.json'
        try:
            services = json.loads(services_path.read_text()) if services_path.exists() else {}
        except json.JSONDecodeError:
            services = {}
        hooks_ready = all(services.get(name, {}).get('healthy') for name in ('attention', 'hidden_states'))
        resources = resource_headroom()
        loads = {gpu: gpu_request_load(gpu) for gpu in range(8)}
        for gpu in range(8):
            load = loads[gpu]
            if load is not None and load['running'] + load['waiting'] == 0:
                idle_since.setdefault(gpu, time.time())
            else:
                idle_since.pop(gpu, None)
            idle_seconds = time.time() - idle_since.get(gpu, time.time())
            if (not hooks_ready or not services.get(f'act{gpu}', {}).get('healthy')
                    or not socket_path() or not resources['can_launch']):
                continue
            launched = 0
            # At most two new cases per card per tick even when metrics are
            # idle; keep MI/service preparation from causing an unbounded burst.
            while launched < 2 and gpu_has_generation_slot(active, gpu, load, idle_seconds):
                candidate = None
                for job in jobs:
                    if job in active or job in completed:
                        continue
                    attempts_path = job_directory(*job) / 'attempts.json'
                    attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
                    if len(attempts) >= attempt_limit(job):
                        failures.append('/'.join(map(str, job)))
                        continue
                    if attempts and time.time() - attempts[-1]['started_at'] < 120:
                        continue
                    candidate = job
                    break
                if candidate is None:
                    break
                active[candidate] = (gpu, launch(*candidate, gpu))
                launched += 1
        output = {'updated_at': time.strftime('%Y-%m-%d %H:%M:%S %z'), 'arms': state,
                  'sweep': SWEEP,
                  'active': [{'arm': a, 'level': k, 'top_k': k if SWEEP == 'skills' else 3,
                              'act_max_iterations': 500 if SWEEP == 'skills' else k,
                              'case': c, 'gpu': g, 'pid': p.pid,
                              'phase': 'cpu_validation' if waiting_for_validation(p.pid) else 'generation'}
                             for (a, k, c), (g, p) in active.items()],
                  'retry_limit': sorted(set(failures)), 'hooks_ready': hooks_ready,
                  'generation_slots_per_gpu': GENERATION_SLOTS,
                  'validation_backlog_per_gpu': VALIDATION_BACKLOG_PER_GPU,
                  'validation_lanes': VALIDATION_LANES, 'request_load': loads,
                  'resource_headroom': resources,
                  'validation_image_recheck': (ROOT / 'runtime_bin/docker').is_file(),
                  'terminal_workspace_guard': True, 'terminal_timeout_cap_seconds': 600}
        temp = ROOT / f'{STATE_PREFIX}progress.tmp'
        temp.write_text(json.dumps(output, indent=2) + '\n')
        temp.replace(ROOT / f'{STATE_PREFIX}progress.json')
        if SWEEP == 'skills' and len(completed) == len(jobs):
            marker = ROOT / 'act_steps_handoff.json'
            if not marker.exists():
                env = os.environ.copy()
                env['MICA_SENSITIVITY_SWEEP'] = 'act_steps'
                with (ROOT / 'act_steps_queue.log').open('a') as log:
                    child = subprocess.Popen(
                        ['/usr/bin/python3', str(Path(__file__).resolve())], env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
                marker.write_text(json.dumps({'pid': child.pid, 'time': time.time(),
                    'levels': [300, 400], 'reference_500': 'historical_k3',
                    'scope': 'all same 106 L1 recovery cases per changed Act redo budget'}))
        if len(completed) == len(jobs) and len(evaluated) == len(ARMS):
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
