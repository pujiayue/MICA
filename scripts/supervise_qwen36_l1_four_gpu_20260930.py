#!/usr/bin/env python3
"""Disjoint continuation shards; unchanged BF16 TP=2 replicas and frozen L1 inputs."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import urllib.request

import yaml
from snapshot_qwen35_9b_l1_partial_eval import latest_rows, valid_patch

CODE = Path('/root/MICA/code_ready')
BASE = Path('/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921')
OUT = BASE / 'completion_20260930'
ROOT = OUT / 'distributed_4gpu_20260930'
ARMS = ('agentracer', 'llmjudge')
MODEL = '/root/data1/models/Qwen3.6-35B-A3B'
CHILDREN = {}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def read_rows(path):
    return latest_rows(path) if path.is_file() else {}


def alive(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1]
        return stat.split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def children(pid):
    result = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True)
    return [int(p) for p, parent in (line.split() for line in result.splitlines())
            if int(parent) == pid]


def pidfile(path):
    try:
        pid = int(path.read_text().strip())
        return pid if alive(pid) else None
    except (FileNotFoundError, ValueError):
        return None


def active_task(arm, lane=0):
    path = (OUT / arm if lane == 0 else ROOT / f'lane1/{arm}') / 'worker.log'
    if not path.is_file():
        return None
    matches = re.findall(r'^\s*\[\d+/\d+\]\s+(\S+)\s*$', path.read_text(errors='replace'), re.M)
    return matches[-1] if matches else None


def fingerprint(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def partition(selected, valid, active):
    pending = [task for task in selected if task not in valid]
    lane0 = [task for task in selected if task in valid]
    if active in pending:
        lane0.append(active)
        pending.remove(active)
    # Balance unfinished work, not historical completed work.
    left = sum(task not in valid for task in lane0)
    lane1 = []
    for task in pending:
        if left <= len(lane1):
            lane0.append(task)
            left += 1
        else:
            lane1.append(task)
    assert set(lane0).isdisjoint(lane1)
    assert set(lane0) | set(lane1) == set(selected)
    assert abs(left - len(lane1)) <= 1
    return lane0, lane1


def create_plan():
    config = yaml.safe_load((CODE / 'configs/yingboyun_qwen36_35b_a3b_new_l1.yaml').read_text())
    second = copy.deepcopy(config)
    for llm in second['llm'].values():
        assert llm['base_url'] == 'http://127.0.0.1:8000/v1'
        llm['base_url'] = 'http://127.0.0.1:8002/v1'
    check = copy.deepcopy(second)
    for llm in check['llm'].values():
        llm['base_url'] = 'http://127.0.0.1:8000/v1'
    assert check == config, 'Only endpoint routing may differ'
    config_path = ROOT / 'lane1.yaml'
    config_path.write_text(yaml.safe_dump(second, sort_keys=False, allow_unicode=True))
    plan = {'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            'lane1_config': str(config_path), 'arms': {}}
    for arm in ARMS:
        selected_path = OUT / f'{arm}_missing.json'
        selected = json.loads(selected_path.read_text())
        rows = read_rows(OUT / arm / 'generation/results.jsonl')
        valid = {task for task, row in rows.items() if valid_patch(row)[0].strip()}
        launcher = pidfile(OUT / arm / 'launcher.pid')
        runners = children(launcher) if launcher else []
        task = active_task(arm) if runners else None
        lane0, lane1 = partition(selected, valid, task)
        for lane, tasks in enumerate((lane0, lane1)):
            save(ROOT / f'lane{lane}/{arm}/tasks.json', tasks)
        plan['arms'][arm] = {
            'original_selection_sha256': hashlib.sha256(selected_path.read_bytes()).hexdigest(),
            'original_launcher_pid': launcher, 'original_runner_pids': runners,
            'active_task': task, 'active_row_fingerprint': fingerprint(rows.get(task)),
            'cutover_complete': not bool(runners), 'completed_at_partition': len(valid),
            'lane0_pending': len(lane0) - len(valid), 'lane1_pending': len(lane1),
            'lane0_tasks': lane0, 'lane1_tasks': lane1}
    save(ROOT / 'partition_manifest.json', plan)
    return plan


def output(lane, arm):
    return OUT / arm if lane == 0 else ROOT / f'lane1/{arm}'


def environment(lane):
    env = os.environ.copy()
    # Our -S controller needs PyYAML; model/runner subprocesses use their own venv.
    env.pop('PYTHONPATH', None)
    env.update(LD_LIBRARY_PATH='/root/data/mica_runtime/conda/mica-py312/lib',
               PATH='/root/data/mica_runtime/venvs/vllm-server/bin:' + env['PATH'],
               TMPDIR=str(BASE / 'runtime/tmp'), XDG_CACHE_HOME=str(BASE / 'runtime/cache'),
               TORCHINDUCTOR_CACHE_DIR=str(BASE / 'runtime/torchinductor'),
               PIP_NO_INDEX='1', UV_OFFLINE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               MICA_ACT_PHYSICAL_GPUS='0,1' if lane == 0 else '2,3')
    return env


def spawn(key, command, env, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab') as stream:
        process = subprocess.Popen(command, cwd=CODE, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    CHILDREN[key] = process
    return process.pid


def healthy(port):
    try:
        request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models',
                                         headers={'Authorization': 'Bearer token-mica'})
        with urllib.request.urlopen(request, timeout=2) as response:
            return any(item['id'] == MODEL for item in json.load(response)['data'])
    except Exception:
        return False


def ensure_service(lane):
    service_root = BASE if lane == 0 else ROOT / 'replica1'
    if not healthy(8000 + 2 * lane) and not pidfile(service_root / 'runtime/service.pid'):
        key = f'service{lane}'
        child = CHILDREN.get(key)
        if child is None or child.poll() is not None:
            env = environment(lane)
            env.update(MICA_SERVICE_ROOT=str(service_root), MICA_ACT_PORT=str(8000 + 2 * lane))
            spawn(key, ['bash', str(CODE / 'scripts/supervise_qwen36_new_l1_services.sh')],
                  env, ROOT / f'service{lane}.log')


def cutover(arm, meta):
    if meta['cutover_complete']:
        return
    rows = read_rows(OUT / arm / 'generation/results.jsonl')
    completed = fingerprint(rows.get(meta['active_task'])) != meta['active_row_fingerprint']
    runners = [pid for pid in meta['original_runner_pids'] if alive(pid)]
    if not completed and runners:
        return
    # Never signal a shared process group. The service and other arm stay alive.
    launcher = meta['original_launcher_pid']
    if launcher and alive(launcher):
        cmd = Path(f'/proc/{launcher}/cmdline').read_bytes()
        assert b'launch_qwen36_new_l1.sh' in cmd and arm.encode() in cmd
        os.kill(launcher, signal.SIGSTOP)
    for pid in runners:
        assert Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()[1] == str(launcher)
        os.kill(pid, signal.SIGSTOP)
        # A next-case tool may have started in the tiny gap after result commit.
        descendants = children(pid)
        for descendant in descendants:
            descendants.extend(children(descendant))
        for descendant in reversed(descendants):
            if alive(descendant):
                try:
                    os.kill(descendant, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGCONT)
    if launcher and alive(launcher):
        os.kill(launcher, signal.SIGTERM)
        os.kill(launcher, signal.SIGCONT)
    # Pending lock release is observed by ensure_worker; retry without duplication.
    meta['cutover_complete'] = True
    meta['cutover_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    save(ROOT / 'partition_manifest.json', PLAN)


def progress(lane, arm, meta):
    tasks = meta[f'lane{lane}_tasks']
    rows = read_rows(output(lane, arm) / 'generation/results.jsonl')
    valid = sum(bool(valid_patch(rows.get(task, {}))[0].strip()) for task in tasks)
    return {'valid': valid, 'total': len(tasks), 'pending': len(tasks) - valid,
            'active_task': active_task(arm, lane)}


def ensure_worker(lane, arm, meta, status):
    if not status['pending'] or (lane == 0 and not meta['cutover_complete']):
        return
    if not healthy(8000 + 2 * lane):
        return
    directory = output(lane, arm)
    if pidfile(directory / 'launcher.pid'):
        return
    key = f'worker{lane}_{arm}'
    child = CHILDREN.get(key)
    if child is not None and child.poll() is None:
        return
    env = environment(lane)
    env.update(MICA_L1_TASK_FILE=str(ROOT / f'lane{lane}/{arm}/tasks.json'),
               MICA_L1_OUTPUT_DIR=str(directory),
               MICA_L1_CONFIG=str(CODE / 'configs/yingboyun_qwen36_35b_a3b_new_l1.yaml')
               if lane == 0 else PLAN['lane1_config'])
    spawn(key, ['bash', str(CODE / 'scripts/launch_qwen36_new_l1.sh'), arm],
          env, ROOT / f'{key}.log')


def finalize():
    for arm in ARMS:
        combined = {}
        for lane in (0, 1):
            rows = read_rows(output(lane, arm) / 'generation/results.jsonl')
            for task in PLAN['arms'][arm][f'lane{lane}_tasks']:
                assert task not in combined
                assert valid_patch(rows[task])[0].strip(), (arm, task)
                combined[task] = rows[task]
        assert set(combined) == set(json.loads((OUT / f'{arm}_missing.json').read_text()))
        path = ROOT / f'merged/{arm}/generation/results.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in combined.values()))
    env = environment(0)
    env['MICA_L1_MERGED_ROOT'] = str(ROOT / 'merged')
    subprocess.run(['/usr/bin/python3', str(CODE / 'scripts/finalize_qwen36_l1_completion_20260930.py')],
                   cwd=CODE, env=env, check=True)
    env.update(SELECT=str(BASE / 'frozen_source/unresolved.json'),
               PREDICTIONS_ROOT=str(OUT / 'predictions'), OUTPUT_ROOT=str(OUT / 'official_eval'),
               MODELS='qwen36-35b-a3b-new-l1-agentracer-test64-completed,qwen36-35b-a3b-new-l1-llmjudge-test64-completed')
    save(ROOT / 'progress.json', {'phase': 'cpu_official_eval', 'updated_at': time.time()})
    subprocess.run(['bash', str(CODE / 'scripts/supervise_mica_official_eval_group.sh')],
                   cwd=CODE, env=env, check=True)
    assert (OUT / 'official_eval/OFFICIAL_COMPLETE').is_file()
    save(ROOT / 'progress.json', {'phase': 'complete', 'updated_at': time.time()})


def main():
    global PLAN
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'supervisor.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (ROOT / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
        manifest = ROOT / 'partition_manifest.json'
        PLAN = json.loads(manifest.read_text()) if manifest.is_file() else create_plan()
        # The old completion supervisor would finalize only the unsplit ledgers.
        ps = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)
        for line in ps.splitlines():
            pid, cmd = line.strip().split(None, 1)
            if cmd == 'bash /root/MICA/code_ready/scripts/supervise_qwen36_l1_completion_20260930.sh':
                os.kill(int(pid), signal.SIGTERM)
        tick = 0
        while True:
            if tick % 20 == 0:
                ensure_service(0)
                ensure_service(1)
            status = {}
            for arm, meta in PLAN['arms'].items():
                expected = hashlib.sha256((OUT / f'{arm}_missing.json').read_bytes()).hexdigest()
                assert expected == meta['original_selection_sha256']
                cutover(arm, meta)
                if tick % 20 == 0:
                    for lane in (0, 1):
                        key = f'lane{lane}_{arm}'
                        status[key] = progress(lane, arm, meta)
                        ensure_worker(lane, arm, meta, status[key])
            if tick % 20 == 0:
                save(ROOT / 'progress.json', {'phase': 'generation', 'updated_at': time.time(), 'workers': status})
            if status and not any(item['pending'] for item in status.values()):
                break
            tick += 1
            time.sleep(0.25)
        finalize()


if __name__ == '__main__':
    main()
