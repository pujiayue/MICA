#!/usr/bin/env python3
"""Dependency-aware unattended preparation; never substitutes legacy methods.

The current SDK transactional transport is a hard scientific prerequisite,
not a user-confirmation prompt. Its absence is reported, never hidden by an
executable placeholder or a false 'ready' flag.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

CODE = Path('/new_disk4/jiayue_pu/MICA/code_ready')
BASE = Path('/new_disk1/jiayue_pu_data/mica_new_verified_mini_matrix_20260915/gptoss20b')
STATE = BASE / 'overnight_20260917'
GATE = BASE / 'artifacts/gate/new_L2_multisignal_train_dev'
KNOWLEDGE = BASE / 'artifacts/K_L1_new'
PY = '/new_disk4/jiayue_pu/MICA/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python'
RUNNER = CODE / 'scripts/run_verified_mini_new_online_gptoss20b_20260916.py'
PHASES = ('explore', 'edit', 'test')


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def process_args():
    rows = []
    for p in Path('/proc').iterdir():
        try:
            if p.name.isdigit() and p.stat().st_uid == os.getuid():
                args = (p / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
                rows.append((int(p.name), args))
        except (OSError, UnicodeError):
            continue
    return rows


def matching_pids(script, processes):
    # Exact argv token, not a substring of an SSH diagnostic command.
    return [pid for pid, args in processes if str(script) in args]


def environment():
    return dict(os.environ, PYTHONPATH=str(CODE) + ':' + str(CODE / 'scripts'),
                MICA_FAISS_PYTHON='/new_disk4/jiayue_pu/miniconda3/bin/python',
                MICA_FORCE_EXTERNAL_FAISS='1', HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', LITELLM_LOCAL_MODEL_COST_MAP='true',
                OPENHANDS_SUPPRESS_BANNER='1')


def ensure(name, script, interpreter, events, processes):
    alive = matching_pids(script, processes)
    if alive:
        return dict(state='running', pids=alive)
    prior = read(STATE / f'{name}.retry.json', {})
    # A failed launch gets exponential backoff, not an endless hot loop.
    n = int(prior.get('launch_count', 0))
    delay = min(900, 30 * (2 ** min(n, 5)))
    if time.time() - prior.get('last_launch_epoch', 0) < delay:
        return dict(state='retry_backoff', retry_after_seconds=delay)
    if not script.is_file():
        return dict(state='missing_script', path=str(script))
    with (STATE / f'{name}.log').open('ab') as log:
        child = subprocess.Popen([interpreter, '-u', str(script)] if interpreter != 'bash'
                                 else ['bash', str(script)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, cwd=CODE, env=environment())
    save(STATE / f'{name}.retry.json', dict(last_launch_epoch=time.time(), launch_count=n + 1,
                                         pid=child.pid))
    events.append(dict(action='started_missing_supervisor', job=name, pid=child.pid))
    return dict(state='launched', pids=[child.pid])


def gate_state():
    progress = read(GATE / 'calibration_progress.json', {})
    manifests = [read(GATE / f'{phase}.json', {}) for phase in PHASES]
    frozen = all(m.get('frozen') is True and m.get('calibration_split') in ('train', 'train_dev')
                 and m.get('heldout_test_observation_count') == 0
                 and m.get('calibration_key') == dict(model='gpt-oss-20b', dataset='swe_verified', execution_phase=phase)
                 and int(m.get('observation_count', 0)) >= 30
                 for phase, m in zip(PHASES, manifests))
    return dict(frozen=frozen and progress.get('state') == 'frozen',
                completed=progress.get('completed', 0), target=progress.get('target', 120),
                heldout_test_observation_count=progress.get('heldout_test_observation_count'))


def knowledge_state():
    manifest = read(KNOWLEDGE / 'manifest.json', {})
    library = KNOWLEDGE / 'library.json'
    valid = (manifest.get('knowledge_id') == 'K_L1_new' and manifest.get('frozen') is True
             and manifest.get('source_method') in ('L1-AgentTracer', 'L1-LLMJudge', 'L1-new-combined')
             and manifest.get('split_role') in ('train', 'train_dev')
             and int(manifest.get('test_trajectory_count', 0)) == 0
             and int(manifest.get('official_resolved_source_count', 0)) > 0
             and int(manifest.get('experience_count', 0)) > 0 and library.is_file())
    if valid:
        valid = hashlib.sha256(library.read_bytes()).hexdigest() == manifest.get('library_sha256')
    return dict(frozen_and_hash_valid=bool(valid), experience_count=manifest.get('experience_count', 0))


def cycle():
    events, jobs = [], {}
    processes = process_args()
    paused = (BASE / 'PAUSE').exists()
    gate, knowledge = gate_state(), knowledge_state()
    if not paused:
        # The original parent freezes K automatically after all source cases
        # finish; this guard also restarts it if it died AFTER training ended.
        jobs['mica_parent'] = ensure('mica_parent', CODE / 'scripts/supervise_gptoss20b_new_methods_gpu0_5_20260915.sh',
                                     'bash', events, processes)
        if not gate['frozen']:
            jobs['train_only_gate_calibration'] = ensure('gate_calibration',
                CODE / 'scripts/calibrate_gptoss_multisignal_train_dev_20260917.py', PY, events, processes)
        # Dependency polling is automatic; no manual approval/launch step.
        # Missing audited runtime must remain an explicit blocked state.
        online = matching_pids(RUNNER, processes)
        if online:
            jobs['post_l1_scheduler'] = dict(state='handed_off_to_online_runner', pids=online)
        else:
            jobs['post_l1_scheduler'] = ensure('post_l1',
                CODE / 'scripts/supervise_gptoss20b_post_l1_new_l2_l3_20260916.sh', 'bash', events, processes)
    blockers = []
    if paused:
        blockers.append('explicit_PAUSE_marker')
    if not knowledge['frozen_and_hash_valid']:
        blockers.append('waiting_train_only_K_L1_new_freeze')
    if not gate['frozen']:
        blockers.append('waiting_train_only_gate_calibration')
    if not RUNNER.is_file():
        blockers.append('implementation_missing_audited_OpenHands_transactional_production_runner')
    elif not os.access(RUNNER, os.X_OK):
        blockers.append('production_runner_not_enabled_after_acceptance')
    status = dict(updated_at=time.strftime('%FT%T'), pid=os.getpid(), paused=paused,
                  manual_launch_required=False,
                  all_experiments_ready=not blockers,
                  implementation_work_remaining=not RUNNER.is_file(),
                  automatic_jobs=jobs, gate=gate, knowledge=knowledge, blockers=blockers,
                  owned_gpus=[0, 1, 2, 3, 4, 5], excluded_gpus=[6, 7],
                  note='No experiment method, decoding budget or validator relaxed. Unknown failures are not fabricated as success.')
    save(STATE / 'status.json', status)
    if events:
        with (STATE / 'events.jsonl').open('a') as f:
            for event in events:
                f.write(json.dumps(dict(time=time.strftime('%FT%T'), **event)) + '\n')
    return status


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / 'daemon.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    (STATE / 'daemon.pid').write_text(str(os.getpid()) + '\n')
    while True:
        try:
            cycle()
        except Exception as exc:
            with (STATE / 'errors.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=time.strftime('%FT%T'), error=repr(exc))) + '\n')
        time.sleep(30)


if __name__ == '__main__':
    main()
