#!/usr/bin/env python3
"""Run Qwen3.5-4B Verified-mini pure AgentTracer and LLMJudge on frozen failures."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/new_disk4/jiayue_pu/MICA')
CODE = ROOT / 'code_ready'
PROJECT = ROOT / 'mica_project'
DATA = Path('/new_disk1/jiayue_pu_data')
PY = str(ROOT / 'official_benchmarks/sources/openhands-benchmarks/.venv/bin/python')
BASE = DATA / 'qwen35_4b_verified_mini50_pure_20260920'
FROZEN = DATA / 'mica_frozen_act_qwen35_4b_20260920/qwen35_4b/swe_verified'
ZERO = PROJECT / 'data/skills_frozen/empty_zero_20260808'
# Lanes 0/1 retain their original endpoints; extra lanes share the same
# per-method/task claim locks and therefore cannot process a case twice.
# Lanes 6-9 double-buffer GPUs 0/4/2/5 while another case is in tools or
# official evaluation. The per-method/task claim lock preserves exclusivity.
# GPU1/3 often wait on Docker/official evaluation while their vLLM queues are
# empty. Two additional claim-locked lanes keep those endpoints productive.
PORTS = (8022, 8018, 8023, 8024, 8025, 8019, 8022, 8018, 8024, 8019,
         8023, 8025)
METHODS = ('agentracer', 'llm_judge')
FEEDBACK_BASELINE = {'agentracer': 'agenttracer', 'llm_judge': 'llm_judge'}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def latest_rows(path):
    rows = {}
    if path.is_file():
        for line in path.read_text(errors='replace').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task = str(row.get('task_id') or '')
            if task:
                rows[task] = row
    return rows


def infrastructure(row):
    return bool(row.get('ca_analysis_failed')) or str(row.get('final_failure_reason') or '').lower() == 'infrastructure' or any(
        str(item.get('reflection_reason') or '').lower() == 'infrastructure'
        for item in row.get('rounds') or [] if isinstance(item, dict)
    )


def jobs():
    manifest = json.loads((FROZEN / 'frozen_manifest.json').read_text())
    assert (manifest['frozen'] and manifest['model'] == 'qwen35_4b'
            and manifest['trajectory_model'] == 'openai/Qwen3.5-4B'
            and manifest['selected_count'] == 50
            and manifest['resolved_count'] == 22
            and manifest['unresolved_count'] == 28
            and manifest['trajectory_count'] == 28
            and not manifest['cross_model_sources_allowed'])
    tasks = json.loads((FROZEN / 'unresolved.json').read_text())
    assert len(tasks) == 28 and len(set(tasks)) == 28
    return [(method, task) for method in METHODS for task in tasks]


def docker_environment(profile):
    env = dict(os.environ, MICA_DOCKER_PROFILE=profile)
    env.pop('MICA_DATASET_DOCKER_HOST', None)
    env.pop('MICA_DATASET_XDG_RUNTIME_DIR', None)
    raw = subprocess.check_output(
        ['bash', '-c', 'source "$1" >/dev/null; env -0', 'bash',
         str(PROJECT / 'scripts/mica_runtime_env_20260814.sh')], env=env)
    env = dict(item.decode().split('=', 1) for item in raw.split(b'\0') if b'=' in item)
    env.update({
        'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'PIP_NO_INDEX': '1', 'UV_OFFLINE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'true',
        'MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE': '1', 'MICA_BUILDKIT_ONLY': '1',
        'MICA_BUILDKIT_VALIDATION': '1', 'MICA_OFFICIAL_TESTSPEC_VALIDATION': '1',
        'MICA_DOCKER_WORKSPACE_ATTEMPTS': '6',
        'MICA_PROTOCOL_REVISION': 'qwen35_4b_verified_mini50_pure_20260920',
        'PAGER': 'cat', 'GIT_PAGER': 'cat', 'SYSTEMD_PAGER': 'cat',
    })
    return env


def route(task):
    repo, issue = task.lower().split('__', 1)
    images = (
        f'xingyaoww/sweb.eval.x86_64.{repo}_s_{issue}:latest',
        f'docker.m.daocloud.io/xingyaoww/sweb.eval.x86_64.{repo}_s_{issue}:latest',
        f'xingyaoww/sweb.eval.x86_64.{repo}_1776_{issue}:latest',
        f'swebench/sweb.eval.x86_64.{repo}_1776_{issue}:latest',
        f'ghcr.io/openhands/eval-agent-server:43376f1-7645fe5-sweb.eval.x86_64.{repo}_1776_{issue}-source-minimal',
        f'ghcr.io/openhands/eval-agent-server:43376f1-sweb.eval.x86_64.{repo}_1776_{issue}-source-minimal',
    )
    for profile in ('emergency_sda', 'newdisk1', 'prewarmed'):
        env = docker_environment(profile)
        for image in images:
            try:
                check = subprocess.run(['docker', 'image', 'inspect', image], env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
            except subprocess.TimeoutExpired:
                continue
            if check.returncode == 0:
                return profile, env
    raise RuntimeError(f'no audited official image for {task}')


def make_config(port, lane):
    source = PROJECT / 'experiments/final_3layer/config_ca_qwen35_local_gpu2_8024.yaml'
    output = BASE / 'runtime' / f'qwen35_4b_verified_{port}_lane{lane}.yaml'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source.read_text()
                      .replace('Qwen3.5-9B', 'Qwen3.5-4B')
                      .replace('127.0.0.1:8024', f'127.0.0.1:{port}'))
    return output


def model_ready(port):
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models',
        headers={'Authorization': 'Bearer token-mica'})
    with urllib.request.urlopen(request, timeout=5) as response:
        return 'Qwen3.5-4B' in {row['id'] for row in json.load(response)['data']}


def valid_generation(path, task):
    row = latest_rows(path).get(task)
    return row if row and not infrastructure(row) and row.get('rounds') else None


def official_status(root, task):
    for path in root.rglob('status.json'):
        try:
            row = json.loads(path.read_text())
        except Exception:
            continue
        if row.get('instance_id') == task:
            status = row.get('official_status') or row.get('status')
            if status in {'resolved', 'unresolved'}:
                return status, row, path
    return None


def run_one(lane, method, task):
    port = PORTS[lane]
    if not model_ready(port):
        raise RuntimeError(f'Qwen3.5-4B endpoint is not ready on {port}')
    job = BASE / 'jobs' / method / task
    job.mkdir(parents=True, exist_ok=True)
    if (job / 'complete.json').is_file():
        return
    with (job / 'claim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (job / 'complete.json').is_file():
            return
        retry = job / 'retry.json'
        if retry.is_file() and json.loads(retry.read_text()).get('retry_after', 0) > time.time():
            return
        # Official evaluation can fail or lack its exact image after a valid
        # recovery has already been generated. Retry that evaluation from the
        # same immutable generation ledger instead of rerunning the locator.
        reusable = None
        for prior in sorted(job.glob('attempt-*'), reverse=True):
            if valid_generation(prior / 'generation/results.jsonl', task):
                reusable = prior
                break
        attempt = reusable or job / f'attempt-{time.time_ns()}'
        if reusable is None:
            attempt.mkdir()
        select = attempt / 'select.json'
        if not select.is_file():
            atomic_json(select, [task])
        try:
            profile, env = route(task)
            if reusable is None:
                config = make_config(port, lane)
                command = [PY, '-u', str(CODE / 'scripts/run_ca_rewind_loop.py'),
                    '--config', str(config), '--traj-dir', str(FROZEN / 'trajectories'),
                    '--task-file', str(select),
                    '--task-metadata', str(PROJECT / 'data/swebench_verified_tasks.json'),
                    '--skills-dir', str(ZERO),
                    '--memory-dir', str(attempt / 'memory'), '--library', str(ZERO / 'library.json'),
                    '--locator', 'tracerv2' if method == 'agentracer' else 'llm_judge',
                    '--max-rounds', '3', '--act-max-iterations', '500',
                    '--swebench-only', '--feedback-baseline', FEEDBACK_BASELINE[method],
                    '--output-dir', str(attempt / 'generation'), '--rewind-output-dir', str(attempt / 'rewind'),
                    '--exp-tag', f'qwen35-4b-{method}-verified-mini50-pure-lane{lane}-20260920']
                atomic_json(attempt / 'command.json', command)
                with (attempt / 'generation.log').open('w') as log:
                    subprocess.run(command, env=env, cwd=CODE, stdout=log,
                        stderr=subprocess.STDOUT, check=False)
            ledger = attempt / 'generation/results.jsonl'
            row = valid_generation(ledger, task)
            if row is None:
                raise RuntimeError('generation remained infrastructure-invalid')
            # Generation may use an alternate audited image on one daemon,
            # while the official harness requires the exact instance image
            # on another. Search all audited local daemons; do not wait only
            # on the generation daemon and regenerate an already valid redo.
            follower_profile = 'newdisk1,emergency,prewarmed'
            follow = [PY, '-u', str(PROJECT / 'scripts/follow_swebench_official_predictions.py'),
                '--rewind-results', str(ledger), '--select', str(select),
                '--dataset', 'princeton-nlp/SWE-bench_Verified',
                '--eval-root', str(attempt / 'official_eval'),
                '--run-id-prefix', f'qwen35_4b_{method}_verified_mini50_pure',
                '--poll-seconds', '15', '--docker-profile-order', follower_profile,
                '--exit-when-complete']
            with (attempt / 'official_eval.log').open('w') as log:
                subprocess.run(follow, env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                    timeout=5400, check=False)
            official = official_status(attempt / 'official_eval', task)
            if official is None:
                raise RuntimeError('official evaluator did not produce a binary result')
            status, status_row, status_path = official
            payload = {'method': method, 'task_id': task, 'port': port, 'lane': lane,
                'docker_profile': profile, 'official_status': status,
                'generation_result': row, 'official_status_path': str(status_path),
                'completed_at': time.time()}
            atomic_json(job / 'complete.json', payload)
            retry.unlink(missing_ok=True)
            ledger_out = BASE / 'results' / method / 'results.jsonl'
            ledger_out.parent.mkdir(parents=True, exist_ok=True)
            with ledger_out.open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(payload, ensure_ascii=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
        except Exception as exc:
            atomic_json(retry, {'error': str(exc), 'retry_after': time.time() + 300,
                'attempt': str(attempt), 'updated_at': time.time()})


def worker(lane):
    work = jobs()
    if lane in (1, 7, 9):
        # Keep Judge on GPU4 and AgentTracer on GPU0 while both have work.
        work = [job for job in work if job[0] == 'llm_judge'] + [
            job for job in work if job[0] == 'agentracer']
    else:
        work = work[lane:] + work[:lane]
    while not (BASE / 'PAUSE').exists():
        pending = False
        for method, task in work:
            if (BASE / 'jobs' / method / task / 'complete.json').is_file():
                continue
            pending = True
            try:
                run_one(lane, method, task)
            except BlockingIOError:
                pass
        if not pending:
            return
        time.sleep(20)


def status(handles=None):
    all_jobs = jobs()
    by_method = {}
    for method in METHODS:
        complete = [json.loads(p.read_text()) for p in (BASE / 'jobs' / method).glob('*/complete.json')]
        by_method[method] = {
            'recovery_target': sum(m == method for m, _ in all_jobs),
            'recovery_complete': len(complete),
            'recovery_resolved': sum(row['official_status'] == 'resolved' for row in complete),
        }
        by_method[method]['merged_mini50_coverage'] = 22 + len(complete)
        by_method[method]['merged_mini50_resolved'] = 22 + by_method[method]['recovery_resolved']
    payload = {'updated_at': time.time(), 'state': 'complete' if all(
        row['recovery_complete'] == row['recovery_target'] for row in by_method.values()) else 'running',
        'methods': by_method, 'workers': {str(k): {'pid': p.pid, 'returncode': p.poll()}
        for k, p in (handles or {}).items()}}
    atomic_json(BASE / 'status.json', payload)
    return payload


def supervise():
    BASE.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs()
    assert len(all_jobs) == 56
    atomic_json(BASE / 'protocol.json', {
        'model': 'Qwen3.5-4B', 'dataset': 'SWE-Verified-mini50',
        'baseline_resolved': 22, 'baseline_unresolved': 28,
        'recovery_target': {'agentracer': 28, 'llm_judge': 28},
        'test_regeneration': False,
        'same_model_for_act_and_feedback_llm': True,
        'same_settings': {'temperature': 1.0, 'top_p': 0.95, 'max_rounds': 3,
            'act_max_iterations': 500, 'skills': False, 'mi': False,
            'frozen_trajectory_root': str(FROZEN)},
    })
    handles = {}
    while not (BASE / 'PAUSE').exists():
        ready = all(model_ready(port) for port in PORTS)
        snapshot = status(handles)
        if snapshot['state'] == 'complete':
            (BASE / '.complete').touch()
            return
        if ready:
            for lane in range(len(PORTS)):
                if lane not in handles or handles[lane].poll() is not None:
                    log = (BASE / f'lane{lane}.log').open('a')
                    handles[lane] = subprocess.Popen([sys.executable, '-u', __file__, '--worker', str(lane)],
                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        time.sleep(30)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(int(sys.argv[2]))
    else:
        with (BASE / 'supervisor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise()
