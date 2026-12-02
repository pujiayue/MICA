#!/usr/bin/env python3
"""Remote, credential-free GPU sampler and durable Codex incident queue."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

DEFAULT_STATE = Path('/root/data1/monitoring/yingboyun_gpu_watchdog')
DEFAULT_EXPERIMENT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def redact(value):
    value = re.sub(r'(?i)(--api-key\s+|Bearer\s+|(?:api[_-]?key|access_token|refresh_token)\s*[=:]\s*)[^\s,;"\']+', r'\1[REDACTED]', value)
    return value


def tail(path, limit=2400):
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return redact(stream.read().decode(errors='replace'))
    except OSError:
        return ''


def command(args, timeout=8):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return result.returncode, redact(result.stdout), redact(result.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, '', str(exc)


def gpu_rows():
    rc, output, error = command(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'])
    if rc:
        return [], error or output
    try:
        rows = [{'index': int(r[0]), 'uuid': r[1].strip(), 'utilization': int(r[2]),
                 'memory_used_mib': int(r[3]), 'memory_total_mib': int(r[4])}
                for r in csv.reader(output.splitlines()) if len(r) == 5]
        return rows, '' if rows else 'No NVIDIA GPUs reported'
    except ValueError as exc:
        return [], f'Unusable NVML sample: {exc}'


def update_timers(state, rows, now, boot_id, interval, threshold):
    """Never stitch observations across a restart or a missed-sample gap."""
    previous = state.get('last_sample_time')
    interrupted = (state.get('boot_id') != boot_id or previous is None
                   or now < previous or now - previous > interval * 2.5)
    old = {} if interrupted else state.get('gpus', {})
    timers, due = {}, []
    for row in rows:
        prior = old.get(row['uuid'], {})
        since = prior.get('zero_since') if row['utilization'] == 0 else None
        if row['utilization'] == 0 and since is None:
            since = now
        timer = dict(row, zero_since=since, zero_seconds=0 if since is None else now - since,
                     last_trigger_time=prior.get('last_trigger_time', 0))
        timers[row['uuid']] = timer
        if timer['zero_seconds'] >= threshold:
            due.append(timer)
    state.update(last_sample_time=now, boot_id=boot_id, gpus=timers)
    return due


def experiment_snapshot(roots):
    snapshots = []
    pending = False
    for root in roots:
        item = {'root': str(root), 'progress': {}, 'services': read_json(root / 'services/status.json')}
        for name in ('progress.json', 'act_steps_progress.json'):
            progress = read_json(root / name)
            if not progress:
                continue
            item['progress'][name] = progress
            arms = progress.get('arms', {})
            pending |= bool(progress.get('active')) or any(
                a.get('valid_generated', 0) < a.get('total', 0) for a in arms.values())
        # A dead queue before its first progress write is still pending work.
        if (root / 'protocol.json').exists() and not item['progress']:
            pending = True
        snapshots.append(item)
    return snapshots, pending


def diagnostic_snapshot(snapshot):
    detail = {'experiments': snapshot}
    rc, output, error = command(['ps', '-eo', 'pid,ppid,etimes,stat,pcpu,args'])
    wanted = ('mica_worker', 'mica_orchestrator', 'sensitivity_queue', 'vllm serve',
              'hookllm_server', 'docker build', 'docker load', 'persist_swebench', 'official_eval')
    detail['processes'] = '\n'.join(l.strip()[:1000] for l in output.splitlines() if any(w in l for w in wanted))[-22000:]
    detail['process_query_error'] = error if rc else ''
    detail['disk'] = command(['df', '-h', '/', '/root/data', '/root/data1'])[1]
    detail['logs'] = {}
    for item in snapshot:
        root = Path(item['root'])
        detail['logs'][str(root / 'queue.log')] = tail(root / 'queue.log')
        picked = set()
        for progress in item['progress'].values():
            for row in progress.get('active', []):
                # One representative per GPU and phase, bounded by GPU count.
                key = (row['gpu'], row.get('phase', 'unknown'))
                if key in picked:
                    continue
                picked.add(key)
                level = row.get('level', row.get('top_k', 3))
                cell = f"{row['arm']}_k{level}" if progress.get('sweep') == 'skills' else f"{row['arm']}_steps{level}"
                log = root / cell / 'cases' / row['case'] / 'worker.log'
                detail['logs'][str(log)] = tail(log, 1600)
    return detail


def sample(args, state):
    now = time.time()
    rows, error = gpu_rows()
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    snapshot, pending = experiment_snapshot(args.experiment_root)
    state.update(updated_at=time.strftime('%Y-%m-%d %H:%M:%S %z'), pending_work=pending,
                 telemetry_error=error, experiment_roots=[str(p) for p in args.experiment_root])
    due = update_timers(state, rows, now, boot, args.interval, args.zero_seconds)
    eligible = [r for r in due if now - r['last_trigger_time'] >= args.cooldown_seconds]
    analysis = read_json(args.state_root / 'active_analysis.json')
    analysis_active = analysis.get('valid_until', 0) > now
    state['codex_analysis_active'] = analysis_active
    if pending and eligible and not analysis_active and now - state.get('last_incident_time', 0) >= args.cooldown_seconds:
        event_id = time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
        event = {'id': event_id, 'kind': 'gpu_idle_180_seconds', 'created_at': now,
                 'zero_threshold_seconds': args.zero_seconds, 'sampling_interval_seconds': args.interval,
                 'gpus': eligible, 'all_gpu_samples': rows, 'diagnostic': diagnostic_snapshot(snapshot)}
        atomic_json(args.state_root / 'requests' / f'{event_id}.json', event)
        for r in eligible:
            state['gpus'][r['uuid']]['last_trigger_time'] = now
        state.update(last_incident_time=now, last_incident_id=event_id)
        print(json.dumps({'event': event_id, 'idle_gpus': [r['index'] for r in eligible]}, ensure_ascii=False), flush=True)
    atomic_json(args.state_root / 'status.json', state)
    # Daily JSONL makes utilization and the actual continuous-zero period auditable.
    with (args.state_root / ('samples-' + time.strftime('%Y%m%d') + '.jsonl')).open('a') as stream:
        stream.write(json.dumps({'time': now, 'pending_work': pending, 'gpus': rows, 'error': error}) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-root', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--experiment-root', type=Path, action='append')
    parser.add_argument('--interval', type=int, default=15)
    parser.add_argument('--zero-seconds', type=int, default=180)
    parser.add_argument('--cooldown-seconds', type=int, default=600)
    parser.add_argument('--ensure', action='store_true')
    parser.add_argument('--daemon', action='store_true')
    parser.add_argument('--next-request', action='store_true')
    parser.add_argument('--enqueue-read-only-test', action='store_true')
    args = parser.parse_args()
    args.experiment_root = args.experiment_root or [DEFAULT_EXPERIMENT]
    args.state_root.mkdir(parents=True, exist_ok=True)
    if args.enqueue_read_only_test:
        snapshot, pending = experiment_snapshot(args.experiment_root)
        rows, error = gpu_rows()
        event_id = time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
        event = {'id': event_id, 'kind': 'read_only_smoke_test', 'created_at': time.time(),
                 'gpus': [], 'all_gpu_samples': rows, 'telemetry_error': error,
                 'pending_work': pending, 'diagnostic': diagnostic_snapshot(snapshot)}
        atomic_json(args.state_root / 'requests' / f'{event_id}.json', event)
        print(json.dumps({'read_only_test_enqueued': event_id}))
        return
    if args.next_request:
        for path in sorted((args.state_root / 'requests').glob('*.json')):
            if not (args.state_root / 'results' / path.name).exists():
                print(path.read_text())
                return
        print('{}')
        return
    if (args.state_root / 'PAUSED').exists():
        return
    lock = (args.state_root / 'monitor.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    if args.ensure:
        # The child takes its own flock; simultaneous cron invocations are harmless.
        fcntl.flock(lock, fcntl.LOCK_UN)
        argv = [sys.executable, str(Path(__file__).resolve()), '--daemon', '--state-root', str(args.state_root),
                '--interval', str(args.interval), '--zero-seconds', str(args.zero_seconds),
                '--cooldown-seconds', str(args.cooldown_seconds)]
        for root in args.experiment_root:
            argv += ['--experiment-root', str(root)]
        with (args.state_root / 'monitor.log').open('a') as log:
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({'monitor_spawned': child.pid}))
        return
    (args.state_root / 'monitor.pid').write_text(str(os.getpid()))
    state = read_json(args.state_root / 'status.json')
    while not (args.state_root / 'PAUSED').exists():
        try:
            sample(args, state)
        except Exception as exc:
            print(f'SAMPLE_ERROR {type(exc).__name__}: {exc}', flush=True)
        if not args.daemon:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
