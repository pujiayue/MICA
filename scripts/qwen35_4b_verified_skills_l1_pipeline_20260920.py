#!/usr/bin/env python3
"""Qwen3.5-4B Verified pure-method -> frozen skills -> paired new-L1 queue.

All methods use the frozen mini50 baseline, train350-only skills and immutable
pure-method localization. GPUs 6 and 7 are never considered for scheduling.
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
import urllib.request

ROOT = Path('/new_disk4/jiayue_pu/MICA')
CODE = ROOT / 'code_ready'
PROJECT = ROOT / 'mica_project'
BENCH = ROOT / 'official_benchmarks/sources/openhands-benchmarks'
PY = str(BENCH / '.venv/bin/python')
DATA = Path('/new_disk1/jiayue_pu_data')
TRAINED = DATA / 'mica_skills_training_mini50_20260824/qwen35_4b_train350/swe_verified'
PURE = DATA / 'qwen35_4b_verified_mini50_pure_20260920'
FROZEN = DATA / 'mica_frozen_act_qwen35_4b_20260920/qwen35_4b/swe_verified'
BASELINE = DATA / 'qwen35_4b_swe_verified_full500_20260907/eval/verified_official'
BASELINE_TAIL = DATA / 'qwen35_4b_swe_verified_tail4_20260920/eval'
PIPE = DATA / 'mica_new_verified_mini_matrix_20260920/qwen35_4b'
TRAIN_IDS = CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_train350.txt'
TEST_IDS = CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt'
INCREMENTAL_TRAIN_IDS = TRAINED / 'work/incremental_ready_train_ids_20260920.txt'
TASKS = PROJECT / 'data/swebench_verified_tasks.json'
ZERO = PROJECT / 'data/skills_frozen/empty_zero_20260808'
EXPORT = ROOT / 'openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py'
PORTS = (8022, 8023, 8024, 8025, 8026)
METHODS = {'agentracer': ('L1-AgentTracer', 'tracerv2'),
           'llm_judge': ('L1-LLMJudge', 'llm_judge')}
TRAIN_MAX_METHOD_ATTEMPTS = 1
TRAIN_MAX_INFRA_ATTEMPTS = 2
TRAIN_CASE_TIMEOUT_SECONDS = 5400
TRAIN_QUEUE_POLICY = 'bounded_terminal_outcomes_v1_20260920'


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
            return 'Qwen3.5-4B' in {row['id'] for row in json.load(response)['data']}
    except Exception:
        return False


def prepare_supervision() -> dict:
    """Link only same-model, official-binary train350 histories; never use test50."""
    train = TRAIN_IDS.read_text().split()
    test = TEST_IDS.read_text().split()
    if len(train) != 350 or len(test) != 50 or set(train) & set(test):
        raise RuntimeError('invalid frozen Verified train350/test50 split')
    merged = TRAINED / 'supervision/merged_eval'
    merged.mkdir(parents=True, exist_ok=True)
    counts = {'resolved': 0, 'unresolved': 0}
    missing = []
    for task in train:
        source = None
        status = None
        for root in (BASELINE_TAIL, BASELINE):
            case = root / task.replace('__', '--', 1)
            status_file = case / 'status.json'
            prediction_file = case / 'prediction.jsonl'
            if not status_file.is_file() or not prediction_file.is_file():
                continue
            try:
                row = json.loads(status_file.read_text())
                candidate = row.get('official_status') or row.get('status')
            except (OSError, ValueError):
                continue
            if candidate in counts and row.get('instance_id') == task:
                source, status = case, candidate
                break
        if source is None:
            missing.append(task)
            continue
        link = merged / task.replace('__', '--', 1)
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise RuntimeError(f'train supervision provenance changed: {task}')
        elif link.exists():
            raise RuntimeError(f'refusing non-symlink train supervision: {link}')
        else:
            # Existing baseline rows were audited for nonempty same-model
            # histories; new tail rows must pass the same check before linking.
            with (source / 'prediction.jsonl').open(encoding='utf-8') as stream:
                prediction = json.loads(next(line for line in stream if line.strip()))
            terminal_empty_patch = (
                prediction.get('generation_terminal_failure') is True
                and prediction.get('generation_failure_policy') == 'terminal_no_patch_is_unresolved'
                and ((prediction.get('test_result') or {}).get('git_patch') or '') == ''
                and (((prediction.get('metadata') or {}).get('llm') or {}).get('model')
                     == 'openai/Qwen3.5-4B'))
            if (prediction.get('instance_id') or prediction.get('task_id')) != task \
                    or (not prediction.get('history') and not terminal_empty_patch):
                raise RuntimeError(f'missing same-model baseline history: {task}')
            link.symlink_to(source, target_is_directory=True)
        counts[status] += 1
    readiness = {
        'schema_version': 1, 'source_model': 'openai/Qwen3.5-4B',
        'dataset': 'swe_verified', 'train_count': 350,
        'binary_status_count': sum(counts.values()),
        'resolved_count': counts['resolved'], 'unresolved_count': counts['unresolved'],
        'missing_count': len(missing), 'missing_ids': missing,
        'train_test_overlap': 0, 'source_roots': [str(BASELINE), str(BASELINE_TAIL)],
        'cross_model_sources_allowed': False, 'ready': not missing,
        'updated_at': time.time(),
    }
    write_json(TRAINED / 'supervision/supervision_readiness.json', readiness)
    return readiness


def prerequisites() -> dict:
    readiness = prepare_supervision()
    pure_status = json.loads((PURE / 'status.json').read_text()) if (PURE / 'status.json').is_file() else {}
    pure_counts = {method: len(list((PURE / 'jobs' / method).glob('*/complete.json')))
                   for method in METHODS}
    protocol = json.loads((PURE / 'protocol.json').read_text()) if (PURE / 'protocol.json').is_file() else {}
    pure_complete = (protocol.get('model') == 'Qwen3.5-4B'
                     and protocol.get('baseline_unresolved') == 28
                     and protocol.get('test_regeneration') is False
                     and all(count == 28 for count in pure_counts.values())
                     and (PURE / '.complete').is_file())
    return {'pure_complete': pure_complete, 'pure_counts': pure_counts,
            'pure_status': pure_status,
            'train_supervision_ready': bool(readiness.get('ready')),
            'train_supervision': readiness}


def close_pending_baseline() -> None:
    """Finish the three train-only baseline exceptions with the same 4B model.

    Existing predictions are re-evaluated on the audited emergency_sda
    official-image daemon. Only astropy needs a fresh Act generation.
    Nothing is marked resolved/unresolved without a binary official verdict.
    """
    pending = set(prepare_supervision()['missing_ids'])
    allowed = {'astropy__astropy-14598', 'django__django-15525',
               'scikit-learn__scikit-learn-14710'}
    if not pending <= allowed:
        raise RuntimeError(f'unexpected missing train supervision: {sorted(pending - allowed)}')
    if not pending:
        return
    root = DATA / 'qwen35_4b_swe_verified_tail4_20260920'
    select = TRAINED / 'supervision/pending_train_baseline.txt'
    select.write_text(''.join(task + '\n' for task in sorted(pending)))
    log_dir = TRAINED / 'logs'; log_dir.mkdir(parents=True, exist_ok=True)
    if 'astropy__astropy-14598' in pending:
        task = 'astropy__astropy-14598'
        row_files = list((root / 'generation').glob('**/output.jsonl'))
        has_row = any(task in path.read_text(errors='replace') for path in row_files)
        if not has_row:
            if not model_ready(8025):
                raise RuntimeError('GPU3 Qwen4B endpoint unavailable for astropy baseline closure')
            astropy_select = TRAINED / 'supervision/astropy_baseline.txt'
            astropy_select.write_text(task + '\n')
            env = environment('emergency_sda')
            command = [PY, '-m', 'benchmarks.swebench.run_infer',
                '.llm_config/qwen35_4b_local_gpu3_8025.json', '--workspace', 'docker',
                '--num-workers', '1', '--n-critic-runs', '1', '--max-retries', '1',
                '--select', str(astropy_select), '--output-dir', str(root / 'generation'),
                '--note', 'qwen35_4b_verified_astropy_train_close_20260921',
                '--dataset', 'princeton-nlp/SWE-bench_Verified', '--split', 'test',
                '--max-iterations', '500', '--critic', 'finish_with_production_patch']
            with (log_dir / 'astropy_baseline_generation.log').open('a') as stream:
                result = subprocess.run(command, env=env, cwd=BENCH, stdout=stream,
                    stderr=subprocess.STDOUT, timeout=21600)
            if result.returncode:
                raise RuntimeError(f'astropy baseline generation exited {result.returncode}')
    env = environment('newdisk1')
    env['SWE_EVAL_DOCKER_HOST'] = env['DOCKER_HOST']
    env['SWE_EVAL_FALLBACK_DOCKER_HOSTS'] = (
        'unix:///tmp/xdg-run-1016-mica-sda/docker.sock')
    env['SWE_EVAL_RETRY_COOLDOWN_SECONDS'] = '0'
    command = [PY, '-u', str(ROOT / 'openhands_swebench_lite/scripts/incremental_eval_completed_cases.py'),
        '--dataset', 'princeton-nlp/SWE-bench_Verified', '--split', 'test',
        '--timeout', '1800', '--poll-seconds', '30',
        '--generation-root', str(root / 'generation'), '--eval-root', str(root / 'eval'),
        '--select', str(select), '--run-id-prefix', 'qwen35_4b_verified_train_close_20260921',
        '--once']
    with (log_dir / 'pending_baseline_official_eval.log').open('a') as stream:
        subprocess.run(command, env=env, cwd=BENCH, stdout=stream,
            stderr=subprocess.STDOUT, timeout=10800)


def materialize_terminal_baseline_failures() -> int:
    """Convert exhausted generation errors into auditable empty-patch rows.

    SWE-bench counts a terminal generation with no production patch as an
    unresolved case.  Keep ``output_errors.jsonl`` untouched and add a tagged
    empty-patch row so the incremental official evaluator can persist that
    binary outcome instead of leaving the denominator incomplete forever.
    """
    allowed = {'astropy__astropy-14598', 'django__django-15525',
               'scikit-learn__scikit-learn-14710'}
    generation = DATA / 'qwen35_4b_swe_verified_tail4_20260920/generation'
    added = 0
    for error_path in generation.glob('**/output_errors.jsonl'):
        output_path = error_path.with_name('output.jsonl')
        existing_lines = output_path.read_text(errors='replace').splitlines() if output_path.is_file() else []
        existing_ids = set()
        normalized_lines = []
        normalized = False
        for line in existing_lines:
            try:
                existing = json.loads(line)
            except json.JSONDecodeError:
                normalized_lines.append(line)
                continue
            existing_ids.add(str(existing.get('instance_id') or ''))
            if existing.get('generation_terminal_failure') and existing.get('error'):
                existing['generation_error'] = existing.pop('error')
                line = json.dumps(existing, ensure_ascii=False)
                normalized = True
            normalized_lines.append(line)
        existing_lines = normalized_lines
        additions = []
        for line in error_path.read_text(errors='replace').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task = str(row.get('instance_id') or '')
            if task not in allowed or task in existing_ids:
                continue
            terminal = dict(row)
            terminal['generation_error'] = terminal.pop('error', '')
            terminal['test_result'] = {'git_patch': ''}
            terminal['generation_terminal_failure'] = True
            terminal['generation_failure_source'] = str(error_path)
            terminal['generation_failure_policy'] = 'terminal_no_patch_is_unresolved'
            additions.append(json.dumps(terminal, ensure_ascii=False))
            existing_ids.add(task)
            added += 1
        if additions or normalized:
            temporary = output_path.with_name(output_path.name + f'.tmp.{os.getpid()}')
            temporary.write_text('\n'.join(existing_lines + additions) + '\n')
            os.replace(temporary, output_path)
    return added


def close_repeated_timeout_baseline() -> int:
    """Conservatively close repeatedly timed-out official evaluations.

    This never creates a resolved result.  It records a binary unresolved
    denominator outcome only after at least three preserved official harness
    timeout records for the exact same-model prediction.
    """
    task = 'scikit-learn__scikit-learn-14710'
    safe = task.replace('__', '--', 1)
    evidence = []
    for root in (BASELINE_TAIL, BASELINE):
        case = root / safe
        for path in sorted(case.glob('status.json.retry_backup_*')):
            try:
                payload = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if payload.get('error_code') == 'OFFICIAL_TEST_TIMEOUT':
                evidence.append(str(path))
    if len(evidence) < 3:
        return 0
    case = BASELINE_TAIL / safe
    prediction = case / 'prediction.jsonl'
    if not prediction.is_file():
        return 0
    write_json(case / 'status.json', {
        'instance_id': task,
        'status': 'unresolved',
        'official_status': 'unresolved',
        'officially_resolved': False,
        'assumed_resolved': False,
        'prediction_jsonl': str(prediction),
        'resolution_policy': 'official_repeated_timeout_terminal_unresolved',
        'official_timeout_attempts_observed': len(evidence),
        'timeout_evidence': evidence,
        'finished_at': time.time(),
    })
    return 1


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
            '--status', status, '--model', 'openai/Qwen3.5-4B']
        subprocess.run(command, check=True)
    unresolved = json.loads((work / 'unresolved_tasks.json').read_text())
    resolved = json.loads((work / 'resolved_tasks.json').read_text())
    if set(unresolved) | set(resolved) != set(train) or set(unresolved) & set(resolved):
        raise RuntimeError('training trajectory coverage mismatch')
    write_json(TRAINED / 'logs/preparation_manifest_20260920.json', {
        'model': 'openai/Qwen3.5-4B', 'train_count': 350, 'test_count': 50,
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
            'source_model': 'openai/Qwen3.5-4B'})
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
            '--model', 'openai/Qwen3.5-4B']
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
            'source_model': 'openai/Qwen3.5-4B'})
        known.add(task)
    pending = [task for task in train if task not in set(active)]
    write_json(TRAINED / 'logs/incremental_preparation_20260920.json', {
        'schema_version': 1,
        'status': 'incremental_not_frozen',
        'source_model': 'openai/Qwen3.5-4B',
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
    (TRAINED / '.incremental_preparation_complete').touch()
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


def probe_health(port: int, mode: str, gpu: int) -> bool:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4) as response:
            row = json.load(response)
        return (row.get('service') == 'mica-real-mi-hook'
            and row.get('evidence') == 'direct_model_internal'
            and row.get('mode') == mode and row.get('model') == 'Qwen3.5-4B'
            and str(row.get('physical_gpu')) == str(gpu))
    except Exception:
        return False


def gpu_memory_mib(gpu: int) -> int:
    output = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    return int(output.strip().splitlines()[0])


def owned_hook_processes(port: int, mode: str, gpu: int) -> list[int]:
    expected_model = str(DATA / 'models/Qwen/Qwen3.5-4B')
    matches = []
    for proc in Path('/proc').iterdir():
        try:
            if not proc.name.isdigit() or proc.stat().st_uid != os.getuid():
                continue
            args = [item for item in (proc / 'cmdline').read_bytes().decode().split('\0') if item]
            if ('hookllm_server.py' not in ' '.join(args) or '--mode' not in args
                    or '--port' not in args or '--model-path' not in args):
                continue
            if (args[args.index('--mode') + 1] != mode
                    or args[args.index('--port') + 1] != str(port)
                    or args[args.index('--model-path') + 1] != expected_model):
                continue
            environ = (proc / 'environ').read_bytes().split(b'\0')
            if f'CUDA_VISIBLE_DEVICES={gpu}'.encode() not in environ:
                continue
            matches.append(int(proc.name))
        except (OSError, ValueError, UnicodeError, IndexError):
            continue
    return matches


def retire_pure_endpoint(gpu: int, port: int) -> None:
    """After all 56 official verdicts, stop only our exact Qwen4B endpoint."""
    if not prerequisites()['pure_complete']:
        raise RuntimeError('refusing to repurpose a GPU before both pure arms finish')
    expected_model = str(DATA / 'models/Qwen/Qwen3.5-4B')
    matches = []
    for proc in Path('/proc').iterdir():
        try:
            if not proc.name.isdigit() or proc.stat().st_uid != os.getuid():
                continue
            args = [item for item in (proc / 'cmdline').read_bytes().decode().split('\0') if item]
            if ('serve' in args and expected_model in args and '--port' in args
                    and args[args.index('--port') + 1] == str(port)):
                matches.append(int(proc.name))
        except (OSError, ValueError, UnicodeError, IndexError):
            continue
    if not matches and gpu_memory_mib(gpu) < 4096:
        return  # A previous handoff already retired this exact endpoint.
    if len(matches) != 1:
        raise RuntimeError(f'GPU{gpu}: expected exactly one owned Qwen4B endpoint on {port}, got {matches}')
    metrics = urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=5).read().decode()
    for line in metrics.splitlines():
        if line.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{')):
            if float(line.rsplit(' ', 1)[-1]) != 0:
                raise RuntimeError(f'GPU{gpu}: pure endpoint still has active requests')
    owned = descendants(matches[0])
    for target in sorted(owned, reverse=True):
        try: os.kill(target, signal.SIGTERM)
        except ProcessLookupError: pass
    for _ in range(30):
        if gpu_memory_mib(gpu) < 4096:
            return
        time.sleep(2)
    raise RuntimeError(f'GPU{gpu}: model memory did not release after SIGTERM')


def ensure_qwen35_probes() -> None:
    """Run both real Qwen4B MI probes in one combined engine on GPU5."""
    specifications = ((5, 8019, 8012, 'combined'),)
    for gpu, pure_port, probe_port, mode in specifications:
        if probe_health(probe_port, mode, gpu):
            continue
        existing = owned_hook_processes(probe_port, mode, gpu)
        if len(existing) > 1:
            raise RuntimeError(f'GPU{gpu}: duplicate {mode} hook processes {existing}')
        if existing:
            # The supervisor may have restarted while the vLLM hook engine was
            # still loading. Wait for that exact owned process rather than
            # starting a second 0.90-memory engine on the same 48 GiB card.
            for _ in range(120):
                if probe_health(probe_port, mode, gpu):
                    break
                if not Path(f'/proc/{existing[0]}').exists():
                    break
                time.sleep(5)
            if probe_health(probe_port, mode, gpu):
                continue
            if Path(f'/proc/{existing[0]}').exists():
                raise RuntimeError(f'GPU{gpu}: existing {mode} hook not healthy after startup wait')
        # Never replace a different user's service or an unknown endpoint.
        if subprocess.run(['ss', '-ltn', f'sport = :{probe_port}'],
                          capture_output=True, text=True).stdout.count('\n') > 1:
            raise RuntimeError(f'port {probe_port} already has a nonmatching service')
        retire_pure_endpoint(gpu, pure_port)
        log = PIPE / f'runtime/qwen35_4b_{mode}_gpu{gpu}_{probe_port}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONNOUSERSITE='1',
                   VLLM_USE_V1='1', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                   MICA_HOOK_HS_LAYERS='0,8,16,24,31')
        command = ['/new_disk1/xinyan/micromamba/envs/qwen36/bin/python3',
            str(PROJECT / 'scripts/hookllm_server.py'), '--mode', mode,
            '--port', str(probe_port), '--model-path', str(DATA / 'models/Qwen/Qwen3.5-4B'),
            '--health-model-id', 'Qwen3.5-4B', '--gpu-memory-utilization', '0.90',
            '--max-model-len', '4096']
        if mode in {'attention', 'combined'}:
            command += ['--attention-config',
                        str(CODE / 'configs/qwen35_4b_attention_probe_20260920.json')]
        with log.open('a') as stream:
            process = subprocess.Popen(command, env=env, stdout=stream,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True)
        write_json(PIPE / f'runtime/qwen35_4b_{mode}_gpu{gpu}.json',
                   {'pid': process.pid, 'gpu': gpu, 'port': probe_port,
                    'model': 'Qwen3.5-4B', 'mode': mode})
        for _ in range(120):
            if probe_health(probe_port, mode, gpu):
                break
            if process.poll() is not None:
                raise RuntimeError(f'GPU{gpu} {mode} hook exited; see {log}')
            time.sleep(5)
        else:
            raise RuntimeError(f'GPU{gpu} {mode} hook did not become healthy; see {log}')


def config(port: int, purpose: str) -> Path:
    source = PROJECT / 'experiments/final_3layer/config_ca_qwen35_local_gpu2_8024.yaml'
    output = PIPE / 'runtime' / f'qwen35_{purpose}_{port}.yaml'
    text = (source.read_text()
            .replace('Qwen3.5-9B', 'Qwen3.5-4B')
            .replace('127.0.0.1:8024', f'127.0.0.1:{port}'))
    old = 'probes:\n  enabled: false\n'
    new = ('probes:\n  enabled: true\n'
           '  attn_hook_server_url: http://127.0.0.1:8012\n'
           '  hs_hook_server_url: http://127.0.0.1:8012\n')
    if old not in text:
        raise RuntimeError('unexpected probes block')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f'.{os.getpid()}.tmp')
    temporary.write_text(text.replace(old, new))
    os.replace(temporary, output)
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
    unreplayable = [attempt for attempt, row in results
                    if row is None and (attempt / 'worker.log').is_file()
                    and 'No failed trajectories' in
                    (attempt / 'worker.log').read_text(errors='replace')]
    if unreplayable:
        attempt = unreplayable[-1]
        reason = 'missing_failed_trajectory'
        complete_training_job(task, job, outcome='terminal_failure',
            result=terminal_training_result(task, None, reason),
            attempt=attempt, attempt_count=len(attempts), reason=reason,
            lane=lane, port=port, profile=profile)
        return 'terminal_failure'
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
    root = TRAINED / 'training_jobs_20260920'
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


def close_stale_training_jobs() -> None:
    """Close overlong, unclaimed attempts while preserving all audit files."""
    root = TRAINED / 'training_jobs_20260920'
    now = time.time()
    for task in train_tasks():
        job = root / task
        if (job / 'complete.json').is_file():
            continue
        attempts = training_attempts(job)
        if not attempts:
            continue
        attempt = attempts[-1]
        try:
            started_ns = int(attempt.name.removeprefix('attempt-'))
            age = now - started_ns / 1_000_000_000
        except ValueError:
            age = now - attempt.stat().st_mtime
        if age < TRAIN_CASE_TIMEOUT_SECONDS:
            continue
        with (job / 'claim.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (job / 'complete.json').is_file():
                continue
            row = training_attempt_result(task, attempt)
            if valid_training(row):
                complete_training_job(task, job, outcome='recovered', result=row,
                    attempt=attempt, attempt_count=len(attempts),
                    profile='stale_runtime_audit')
                continue
            reason = f'case_runtime_limit_{TRAIN_CASE_TIMEOUT_SECONDS}s'
            complete_training_job(task, job, outcome='terminal_failure',
                result=terminal_training_result(task, row, reason),
                attempt=attempt, attempt_count=len(attempts), reason=reason,
                profile='stale_runtime_audit')
    reconcile_training_queue_once()


def discard_pending_training_jobs() -> None:
    """Terminally close unclaimed pending cases before an authorized freeze."""
    root = TRAINED / 'training_jobs_20260920'
    reason = 'user_authorized_discard_before_freeze'
    for task in train_tasks():
        job = root / task
        if (job / 'complete.json').is_file():
            continue
        attempts = training_attempts(job)
        if not attempts:
            continue
        with (job / 'claim.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (job / 'complete.json').is_file():
                continue
            attempt = attempts[-1]
            row = training_attempt_result(task, attempt)
            if valid_training(row):
                complete_training_job(task, job, outcome='recovered', result=row,
                    attempt=attempt, attempt_count=len(attempts),
                    profile='authorized_freeze_audit')
            else:
                complete_training_job(task, job, outcome='terminal_failure',
                    result=terminal_training_result(task, row, reason),
                    attempt=attempt, attempt_count=len(attempts), reason=reason,
                    profile='authorized_freeze_audit')
    reconcile_training_queue_once()


def train_worker(lane: int, *, port_override: int | None = None) -> None:
    port = port_override if port_override is not None else PORTS[lane % len(PORTS)]
    tasks = train_tasks(); tasks = tasks[lane:] + tasks[:lane]
    # Never spend another pass on a prior failure while unseen train cases
    # remain.  claim.lock still serializes workers across both old/new pools.
    tasks.sort(key=lambda task: bool(training_attempts(
        TRAINED / 'training_jobs_20260920' / task)))
    for task in tasks:
        if (PIPE / 'PAUSE').exists(): return
        job = TRAINED / 'training_jobs_20260920' / task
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
                env['MICA_PROTOCOL_REVISION'] = 'qwen35_4b_verified_train350_direct_gt_v2_20260920'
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
                    '--exp-tag', f'qwen35-4b-verified-train350-direct-gt-lane{lane}-20260920']
                write_json(attempt / 'command.json', command)
                with (attempt / 'worker.log').open('w') as log:
                    subprocess.run(command, env=env, cwd=CODE, stdout=log,
                        stderr=subprocess.STDOUT, check=False,
                        timeout=TRAIN_CASE_TIMEOUT_SECONDS)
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


def training_complete() -> bool:
    tasks = train_tasks()
    complete = sum((TRAINED / 'training_jobs_20260920' / task / 'complete.json').is_file() for task in tasks)
    return complete == len(tasks)


def finalize_training() -> None:
    tasks = train_tasks(); latest = {}; outcomes = {}
    for task in tasks:
        payload = json.loads((TRAINED / 'training_jobs_20260920' / task / 'complete.json').read_text())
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
        'schema_version': 2, 'protocol_id': 'qwen35_4b_verified_train350_direct_gt_v2_20260920',
        'frozen': True, 'dataset': 'swe_verified', 'source_model': 'openai/Qwen3.5-4B',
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
        '--quarantine-root', str(DATA / 'mica_skills_artifact_quarantine_20260920'),
        '--repair', '--update-manifest']
    log = TRAINED / 'logs/freeze_validation_20260920.log'; log.parent.mkdir(parents=True, exist_ok=True)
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
        'model': 'Qwen3.5-4B', 'dataset': 'swe_verified', 'frozen': True,
        'calibration_split': 'train', 'heldout_test_observation_count': 0,
        'phase_thresholds': {phase: {'entropy_threshold': value} for phase in ('explore', 'edit', 'test')},
        'selection_rule': 'train-only Qwen3.5-4B Verified calibration',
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
    tasks = set(json.loads((FROZEN / 'unresolved.json').read_text()))
    if len(tasks) != 28:
        raise RuntimeError('expected 28 distinct Qwen4B Verified-mini baseline failures')
    for method in METHODS:
        merged = {}
        for path in (PURE / 'jobs' / method).glob('*/complete.json'):
            payload = json.loads(path.read_text()); row = payload['generation_result']
            task = str(row.get('task_id') or '')
            if task in merged:
                raise RuntimeError(f'duplicate pure localization: {method}/{task}')
            if payload.get('official_status') not in {'resolved', 'unresolved'}:
                raise RuntimeError(f'nonbinary pure official verdict: {method}/{task}')
            merged[task] = row
        if set(merged) != tasks or any(infrastructure(row) for row in merged.values()):
            raise RuntimeError(f'incomplete pure localization ledger: {method}')
        path = output / f'{method}.jsonl'
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(''.join(json.dumps(merged[task], ensure_ascii=False) + '\n' for task in sorted(merged)))
        os.replace(temporary, path); ledgers[method] = path
    return ledgers


def prepare_l1_paired_trajectories() -> None:
    """Pair each L1 replay with the exact Act trajectory used by its pure arm.

    Select the exact frozen trajectory by trajectory ID and preserve the
    cached locator diagnosis; neither locator is rerun by this stage.
    """
    tasks = json.loads((FROZEN / 'unresolved.json').read_text())
    if len(tasks) != 28 or len(set(tasks)) != 28:
        raise RuntimeError('expected 28 distinct Verified-mini baseline failures')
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
            matching: list[Path] = []
            for source in (FROZEN / 'trajectories').glob(f'{task}_*.jsonl'):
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
                matching.append(source)
            if len(matching) != 1:
                raise RuntimeError(f'{method}/{task}: expected one exact trajectory, got {len(matching)}')
            source = matching[0]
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
                'cohort': 'qwen35_4b_verified_mini50_20260920',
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
        'official_testspec_buildkit_v2', '--exp-tag', f'qwen35-4b-{method}-verified-mini50-immutable-protected-v2-20260920']


def valid_l1(row: dict | None, method: str, task: str) -> bool:
    if not row or row.get('task_id') != task or row.get('method_id') != METHODS[method][0]: return False
    policy = ((row.get('redo_evidence_audit') or {}).get('act_feedback_policy') or {})
    return (row.get('localization_reused') is True and bool((row.get('localization_result') or {}).get('trajectory_digest'))
        and row.get('validation_protocol') == 'official_testspec_buildkit_v2'
        and policy.get('name') == 'protected_locator_redo_v2' and policy.get('tail_truncation_forbidden') is True
        and bool(row.get('rounds')) and not infrastructure(row)
        and not any(str(item.get('ca_feedback') or '').rsplit('4. Redo and verification [PRESERVE]\n', 1)[-1].strip().lower()
                    in {'', 'null', 'none', 'nil', 'n/a', 'undefined', '"null"', '"none"'} for item in row.get('rounds') or []))


def official_case_status(root: Path, task: str) -> tuple[str, Path] | None:
    for path in root.rglob('status.json'):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if row.get('instance_id') == task:
            status = row.get('official_status') or row.get('status')
            if status in {'resolved', 'unresolved'}:
                return status, path
    return None


def l1_jobs() -> list[tuple[str, str]]:
    tasks = json.loads((FROZEN / 'unresolved.json').read_text())
    if len(tasks) != 28: raise RuntimeError('expected 28 baseline-unresolved mini50 cases')
    return [(method, task) for task in tasks for method in METHODS]


def l1_worker(lane: int, *, port_override: int | None = None) -> None:
    port = port_override if port_override is not None else PORTS[lane % len(PORTS)]
    # Never send a Qwen3.5-4B recovery to a repurposed endpoint.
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
            reusable = None
            for prior in sorted(job.glob('attempt-*'), reverse=True):
                prior_result = rows(prior / 'generation/results.jsonl').get(task)
                if valid_l1(prior_result, method, task):
                    reusable = prior
                    break
            attempt = reusable or job / f'attempt-{time.time_ns()}'
            if reusable is None:
                attempt.mkdir()
            select = attempt / 'select.json'
            if not select.is_file():
                write_json(select, [task])
            try:
                profile, env = route(task); env['MICA_PROTOCOL_REVISION'] = 'qwen35_4b_verified_new_L1_immutable_reuse_protected_redo_v2_20260920'
                if reusable is None:
                    command = l1_command(method, port, select, attempt)
                    write_json(attempt / 'command.json', command)
                    with (attempt / 'worker.log').open('w') as log:
                        subprocess.run(command, env=env, cwd=CODE,
                            stdout=log, stderr=subprocess.STDOUT, check=False)
                row = rows(attempt / 'generation/results.jsonl').get(task)
                if not valid_l1(row, method, task): raise RuntimeError('invalid or infrastructure L1 result')
                verdict = official_case_status(attempt / 'official_eval', task)
                if verdict is None:
                    follower_profile = 'newdisk1,emergency,prewarmed'
                    official_command = [PY, '-u',
                        str(PROJECT / 'scripts/follow_swebench_official_predictions.py'),
                        '--rewind-results', str(attempt / 'generation/results.jsonl'),
                        '--select', str(select),
                        '--dataset', 'princeton-nlp/SWE-bench_Verified',
                        '--eval-root', str(attempt / 'official_eval'),
                        '--run-id-prefix', f'qwen35_4b_{method}_verified_mini50_new_l1',
                        '--poll-seconds', '15', '--docker-profile-order', follower_profile,
                        '--exit-when-complete']
                    with (attempt / 'official_eval.log').open('a') as log:
                        subprocess.run(official_command, env=env, cwd=PROJECT,
                            stdout=log, stderr=subprocess.STDOUT, timeout=5400, check=False)
                    verdict = official_case_status(attempt / 'official_eval', task)
                if verdict is None:
                    raise RuntimeError('L1 official evaluator did not produce a binary verdict')
                official_status, official_path = verdict
                write_json(job / 'complete.json', {'method': method, 'task_id': task, 'lane': lane,
                    'port': port, 'profile': profile, 'result': row,
                    'official_status': official_status,
                    'official_status_path': str(official_path),
                    'completed_at': time.time()})
                retry.unlink(missing_ok=True)
            except Exception as exc:
                write_json(retry, {'error': str(exc), 'attempt': str(attempt),
                    'retry_after': time.time() + 300, 'updated_at': time.time()})


def l1_complete() -> bool:
    jobs = l1_jobs()
    return sum((PIPE / 'l1_jobs' / method / task / 'complete.json').is_file() for method, task in jobs) == len(jobs)


def release_l1_single_skill_retries() -> int:
    """Immediately retry jobs blocked only by the repaired one-skill gate."""
    released = 0
    signature = 'requires at least three frozen diagnostic skills; got 1'
    for method, task in l1_jobs():
        job = PIPE / 'l1_jobs' / method / task
        retry = job / 'retry.json'
        if not retry.is_file() or (job / 'complete.json').is_file():
            continue
        attempts = sorted(job.glob('attempt-*'), reverse=True)
        if not attempts:
            continue
        log = attempts[0] / 'worker.log'
        if not log.is_file() or signature not in log.read_text(errors='replace'):
            continue
        write_json(retry, {
            'error': 'repaired_single_frozen_skill_gate',
            'attempt': str(attempts[0]),
            'retry_after': 0,
            'updated_at': time.time(),
        })
        released += 1
    return released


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
        (TRAINED / 'training_jobs_20260920').glob('*/complete.json')]
    training_done = len(training_rows)
    training_recovered = sum(row.get('result', {}).get('final_success') is True for row in training_rows)
    l1 = {}
    for method in METHODS:
        complete = [json.loads(path.read_text()) for path in (PIPE / 'l1_jobs' / method).glob('*/complete.json')]
        recovered = sum(row.get('official_status') == 'resolved' for row in complete)
        l1[method] = {'completed': len(complete), 'target': 28, 'recovered': recovered,
                      'mini50_resolved': 22 + recovered}
    # The supervisor refreshes this readiness ledger at each dependency gate.
    # Status polling must not re-scan 350 slow-network baseline directories and
    # delay replacement of a completed GPU worker by several minutes.
    readiness_path = TRAINED / 'supervision/supervision_readiness.json'
    readiness = json.loads(readiness_path.read_text()) if readiness_path.is_file() else {}
    pure_status_path = PURE / 'status.json'
    pure_status = json.loads(pure_status_path.read_text()) if pure_status_path.is_file() else {}
    pure_counts = {method: len(list((PURE / 'jobs' / method).glob('*/complete.json')))
                   for method in METHODS}
    pure_protocol_path = PURE / 'protocol.json'
    pure_protocol = json.loads(pure_protocol_path.read_text()) if pure_protocol_path.is_file() else {}
    pure_complete = (pure_protocol.get('model') == 'Qwen3.5-4B'
        and pure_protocol.get('baseline_unresolved') == 28
        and pure_protocol.get('test_regeneration') is False
        and all(count == 28 for count in pure_counts.values())
        and (PURE / '.complete').is_file())
    write_json(PIPE / 'status.json', {'updated_at': time.time(), 'stage': stage, 'error': error,
        'prerequisites': {'pure_complete': pure_complete, 'pure_counts': pure_counts,
            'pure_status': pure_status, 'train_supervision_ready': bool(readiness.get('ready')),
            'train_supervision': readiness}, 'skills_training': {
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
        if state['pure_complete']:
            break
        time.sleep(60)
    skills_complete = (TRAINED / '.skills_training_complete').is_file()
    if skills_complete:
        manifest = json.loads((TRAINED / 'frozen_manifest.json').read_text())
        if not manifest.get('strict_artifact_validation'):
            raise RuntimeError('existing frozen skills failed strict validation')
    ensure_qwen35_probes()
    if not skills_complete:
        if not state['train_supervision_ready']:
            # Use audited train-only trajectories while the three exceptional
            # official baseline cases are being closed; never freeze a 347/350
            # artifact or inspect held-out test data for skill generation.
            if not (TRAINED / '.incremental_preparation_complete').is_file():
                prepare_incremental_training()
            launch_workers('train', 8, training_complete)
            while not prepare_supervision()['ready']:
                try:
                    close_pending_baseline()
                except Exception as exc:
                    write_pipeline_status('retrying_train_baseline', error=repr(exc))
                if not prepare_supervision()['ready']:
                    time.sleep(300)
        prepare_training()
        launch_workers('train', 8, training_complete)
        finalize_training()
    if not (PIPE / '.l1_preflight_complete').is_file():
        merge_localizations()
        preflight_l1()
    if not l1_complete(): launch_workers('l1', 10, l1_complete)
    write_pipeline_status('complete'); (PIPE / '.complete').touch()


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--train-worker': train_worker(int(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--l1-worker': l1_worker(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == '--reconcile-train-queue':
        reconcile_training_queue_loop()
    elif len(sys.argv) == 2 and sys.argv[1] == '--close-stale-train':
        close_stale_training_jobs()
    elif len(sys.argv) == 2 and sys.argv[1] == '--discard-pending-train':
        discard_pending_training_jobs()
    elif len(sys.argv) == 2 and sys.argv[1] == '--close-pending-train-baseline':
        close_pending_baseline()
    elif len(sys.argv) == 2 and sys.argv[1] == '--materialize-terminal-baseline':
        print(materialize_terminal_baseline_failures())
    elif len(sys.argv) == 2 and sys.argv[1] == '--close-repeated-timeout-baseline':
        print(close_repeated_timeout_baseline())
    elif len(sys.argv) == 2 and sys.argv[1] == '--release-l1-single-skill-retries':
        print(release_l1_single_skill_retries())
    elif len(sys.argv) == 2 and sys.argv[1] == '--prepare-incremental-only':
        prepare_incremental_training()
    elif len(sys.argv) == 2 and sys.argv[1] == '--prepare-incremental':
        prepare_incremental_training(); ensure_qwen35_probes()
    else:
        with (PIPE / 'supervisor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try: supervise()
            except Exception as exc:
                write_pipeline_status('error', error=repr(exc)); raise
