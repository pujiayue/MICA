#!/usr/bin/env python3
"""Independently re-evaluate three pure-Judge patches; never relabel L1."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from qwen35_verified_skills_l1_pipeline_20260917 import environment

DATA = Path('/new_disk1/jiayue_pu_data')
PROJECT = Path('/new_disk4/jiayue_pu/MICA/mica_project')
PY = '/new_disk4/jiayue_pu/MICA/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python'
SOURCE = DATA / 'mica_methods_mini50_strict_20260909/qwen35_9b/llm_judge/swe_verified/recovery_eval'
OUT = DATA / 'mica_new_verified_mini_matrix_20260917/qwen35_9b/audits/pure_llmjudge_fallback_20260920'
IDS = ('django__django-11848', 'django__django-12143', 'django__django-12713')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    predictions = []
    provenance = []
    for task in IDS:
        case = SOURCE / task.replace('__', '--', 1)
        status_path = case / 'status.json'
        status = json.loads(status_path.read_text())
        if status != {'instance_id': task, 'status': 'resolved'}:
            raise RuntimeError(f'not a matching binary pure-Judge success: {task}')
        patches = list((case / 'harness/logs/run_evaluation').glob('**/patch.diff'))
        if len(patches) != 1:
            raise RuntimeError(f'expected one evaluated patch for {task}: {len(patches)}')
        patch = patches[0].read_text()
        if not patch.strip():
            raise RuntimeError(f'empty previously resolved patch: {task}')
        predictions.append({
            'instance_id': task,
            'model_patch': patch,
            'model_name_or_path': 'qwen35-9b-pure-llmjudge-audit-only',
        })
        provenance.append({
            'task_id': task,
            'source_status_path': str(status_path),
            'source_patch_path': str(patches[0]),
            'patch_sha256': hashlib.sha256(patch.encode()).hexdigest(),
        })
    select = OUT / 'pure_official_wins_3.txt'
    prediction_path = OUT / 'pure_official_wins_3.predictions.jsonl'
    select.write_text('\n'.join(IDS) + '\n')
    prediction_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in predictions))
    (OUT / 'source_provenance.json').write_text(json.dumps({
        'dataset': 'SWE-Verified-mini50',
        'split': 'test',
        'source_method': 'pure LLM-as-Judge',
        'audit_only_not_L1_result': True,
        'cases': provenance,
        'created_at': time.time(),
    }, indent=2) + '\n')
    env = environment('newdisk1')
    env.update({'MICA_OFFLINE_BUILD': '1', 'MICA_PROTOCOL_REVISION':
                'qwen35_9b_pure_llmjudge_official_reaudit_only_20260920'})
    command = [
        PY, '-u', str(PROJECT / 'scripts/follow_swebench_official_predictions.py'),
        '--predictions', str(prediction_path), '--select', str(select),
        '--dataset', 'princeton-nlp/SWE-bench_Verified',
        '--eval-root', str(OUT / 'fresh_official_eval'),
        '--run-id-prefix', 'qwen35_9b_pure_llmjudge_fresh_audit_20260920',
        '--poll-seconds', '20', '--docker-profile-order', 'newdisk1',
        '--exit-when-complete',
    ]
    print('Fresh official audit launched for ' + ', '.join(IDS), flush=True)
    completed = subprocess.run(command, cwd=PROJECT, env=env, check=False)
    results = {}
    for task in IDS:
        status_path = OUT / 'fresh_official_eval' / task.replace('__', '--', 1) / 'status.json'
        results[task] = json.loads(status_path.read_text()) if status_path.is_file() else None
    summary = {'dataset': 'SWE-Verified-mini50', 'audit_only_not_L1_result': True,
               'source_method': 'pure LLM-as-Judge', 'cases': results,
               'binary': sum(bool(x and x.get('status') in {'resolved', 'unresolved'})
                             for x in results.values()),
               'resolved': sum(bool(x and x.get('status') == 'resolved')
                               for x in results.values()),
               'follower_exit_code': completed.returncode, 'completed_at': time.time()}
    (OUT / 'fresh_official_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
