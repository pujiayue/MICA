#!/usr/bin/env python3
"""Audit, but do not relabel, pure-Judge wins missed by Qwen9B new L1."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from qwen35_verified_skills_l1_pipeline_20260917 import environment
from run_ca_rewind_loop import validate_patch_in_instance_image

DATA = Path('/new_disk1/jiayue_pu_data')
SOURCE = DATA / 'mica_methods_mini50_strict_20260909/qwen35_9b/llm_judge/swe_verified/recovery_eval'
LOCALIZATIONS = DATA / 'qwen35_9b_verified_mini50_pure_closure_20260917/merged_localization/llm_judge.jsonl'
L1 = DATA / 'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_jobs/llm_judge'
TASKS = Path('/new_disk4/jiayue_pu/MICA/mica_project/data/swebench_verified_tasks.json')
OUT = DATA / 'mica_new_verified_mini_matrix_20260917/qwen35_9b/audits/pure_llmjudge_fallback_20260920'


def main(task: str) -> None:
    if task not in {
        'django__django-11848', 'django__django-12143', 'django__django-12713'
    }:
        raise ValueError('case is not in the pre-audited pure-official-success discrepancy set')
    source_case = SOURCE / task.replace('__', '--', 1)
    status_path = source_case / 'status.json'
    status = json.loads(status_path.read_text())
    if status.get('instance_id') != task or status.get('status') != 'resolved':
        raise RuntimeError('pure official verdict is not a matching resolved case')
    patch_paths = list((source_case / 'harness/logs/run_evaluation').glob('**/patch.diff'))
    if len(patch_paths) != 1:
        raise RuntimeError(f'expected one official-evaluated patch, found {len(patch_paths)}')
    patch_path = patch_paths[0]
    patch = patch_path.read_text()
    if not patch.strip():
        raise RuntimeError('official-evaluated patch is empty')
    patch_sha = hashlib.sha256(patch.encode()).hexdigest()
    pure_rows = {row['task_id']: row for row in map(json.loads, LOCALIZATIONS.read_text().splitlines())}
    pure = pure_rows[task]
    matching_rounds = []
    for round_row in pure.get('rounds') or []:
        trajectory = Path(str(round_row.get('new_trajectory_path') or ''))
        if not trajectory.is_file():
            continue
        for line in trajectory.read_text(errors='replace').splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get('record_type') == 'finish' and record.get('final_patch') == patch:
                matching_rounds.append({'round': round_row.get('round_num'), 'trajectory': str(trajectory)})
    if not matching_rounds:
        raise RuntimeError('official patch does not match any pure-Judge replay trajectory')
    l1 = json.loads((L1 / task / 'complete.json').read_text())['result']
    if l1.get('method_id') != 'L1-LLMJudge' or l1.get('localization_reused') is not True:
        raise RuntimeError('L1 was not a valid paired frozen-localization case')
    metadata = {row['instance_id']: row for row in json.loads(TASKS.read_text())}[task]
    ftp = metadata.get('FAIL_TO_PASS') or metadata.get('fail_to_pass')
    ptp = metadata.get('PASS_TO_PASS') or metadata.get('pass_to_pass')
    if isinstance(ftp, str):
        ftp = json.loads(ftp)
    if isinstance(ptp, str):
        ptp = json.loads(ptp)
    if not ftp:
        raise RuntimeError('missing official FAIL_TO_PASS test metadata')

    OUT.mkdir(parents=True, exist_ok=True)
    env = environment('newdisk1')
    env.update({
        'MICA_VALIDATION_TMP': str(DATA / 'mica_validation_tmp'),
        'MICA_VALIDATION_AUDIT_ROOT': str(OUT / 'buildkit_artifacts'),
    })
    os.environ.update(env)
    t0 = time.time()
    passed, evidence, infrastructure = validate_patch_in_instance_image(
        task, patch, metadata.get('test_patch') or None,
        list(ftp), list(ptp or []), metadata,
    )
    result = {
        'task_id': task,
        'source_method': 'pure_llm_judge',
        'source_official_status': 'resolved',
        'source_official_status_path': str(status_path),
        'source_official_patch_path': str(patch_path),
        'source_official_patch_sha256': patch_sha,
        'matching_pure_replay_rounds': matching_rounds,
        'pure_internal_final_success': bool(pure.get('final_success')),
        'l1_native_final_success': bool(l1.get('final_success')),
        'l1_localization_reused': True,
        'current_validation_protocol': 'official_testspec_buildkit_v2',
        'current_validation_runtime_revision': 'pytest_reporting_and_shell_rc_v3_20260916',
        'current_validation_passed': bool(passed),
        'current_validation_infrastructure_error': bool(infrastructure),
        'current_validation_evidence_tail': str(evidence)[-4000:],
        'elapsed_seconds': time.time() - t0,
        'audited_at': time.time(),
        'historical_l1_result_modified': False,
    }
    path = OUT / f'{task}.json'
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)
    print(json.dumps({k: result[k] for k in (
        'task_id', 'source_official_patch_sha256',
        'current_validation_passed', 'current_validation_infrastructure_error',
        'elapsed_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task_id')
    main(parser.parse_args().task_id)
