#!/usr/bin/env python3
"""Automatically grade the revised, label-blind L1-LLMJudge arm."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from qwen35_verified_skills_l1_pipeline_20260917 import environment

ROOT = Path('/new_disk4/jiayue_pu/MICA')
CODE = ROOT / 'code_ready'
PROJECT = ROOT / 'mica_project'
PY = str(ROOT / 'official_benchmarks/sources/openhands-benchmarks/.venv/bin/python')
ASSEMBLER = CODE / 'scripts/assemble_qwen35_9b_l1_llmjudge_blind_fallback_20260920.py'
FOLLOWER = PROJECT / 'scripts/follow_swebench_official_predictions.py'
OUT = Path('/new_disk1/jiayue_pu_data/mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920')


def write_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, path)


def status(selected: list[str], state: str, error: str = '') -> dict:
    records = {}
    for task in selected:
        path = OUT / 'official_eval' / task.replace('__', '--', 1) / 'status.json'
        if path.is_file():
            try:
                row = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                row = {}
            if row.get('instance_id') == task:
                records[task] = row.get('status')
    binary = sum(value in {'resolved', 'unresolved'} for value in records.values())
    resolved = sum(value == 'resolved' for value in records.values())
    payload = {
        'protocol': 'L1-LLMJudge + label-blind pure-patch fallback v1',
        'state': state,
        'selected_recovery_cases': len(selected),
        'recovery_target': 34,
        'official_binary': binary,
        'official_resolved': resolved,
        'baseline_resolved_frozen': 16,
        'combined_mini50_resolved_if_complete': 16 + resolved if binary == 34 else None,
        'pending_selected_cases': sorted(set(selected) - {
            task for task, value in records.items() if value in {'resolved', 'unresolved'}
        }),
        'source_l1_results_overwritten': False,
        'test_verdicts_used_for_patch_selection': False,
        'last_error': error,
        'updated_at': time.time(),
    }
    write_json(OUT / 'status.json', payload)
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = environment('newdisk1')
        env.update({
            'MICA_OFFLINE_BUILD': '1',
            'MICA_PROTOCOL_REVISION': 'qwen35_9b_l1_llmjudge_blind_pure_fallback_v1_20260920',
        })
        last_binary_count = -1
        while not (OUT / 'PAUSE').exists():
            assembled = subprocess.run([PY, str(ASSEMBLER)], cwd=CODE, env=env,
                                       capture_output=True, text=True, check=False)
            if assembled.returncode:
                print('assembly failed: ' + assembled.stderr[-1000:], flush=True)
                status([], 'assembly_error', assembled.stderr[-1000:])
                time.sleep(60)
                continue
            selected = [x for x in (OUT / 'selected.txt').read_text().splitlines() if x]
            if not selected:
                status(selected, 'waiting_for_l1')
                time.sleep(60)
                continue
            snapshot = status(selected, 'running')
            if len(selected) == 34 and snapshot['official_binary'] == 34:
                status(selected, 'complete')
                (OUT / '.complete').touch()
                print('full revised arm complete: 34/34', flush=True)
                return
            if snapshot['official_binary'] == len(selected) and len(selected) < 34:
                status(selected, 'waiting_for_last_l1_case')
                time.sleep(60)
                continue
            if snapshot['official_binary'] == last_binary_count:
                print(f'retrying official evaluator at {snapshot["official_binary"]}/{len(selected)}', flush=True)
            last_binary_count = snapshot['official_binary']
            command = [
                PY, '-u', str(FOLLOWER),
                '--predictions', str(OUT / 'predictions.jsonl'),
                '--select', str(OUT / 'selected.txt'),
                '--dataset', 'princeton-nlp/SWE-bench_Verified',
                '--eval-root', str(OUT / 'official_eval'),
                '--run-id-prefix', 'qwen35_9b_l1_llmjudge_blind_pure_fallback_v1_20260920',
                '--poll-seconds', '20',
                '--docker-profile-order', 'newdisk1,emergency,prewarmed',
                '--exit-when-complete',
            ]
            try:
                with (OUT / 'official_eval.log').open('a') as log:
                    subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=7200, check=False)
            except subprocess.TimeoutExpired:
                print('official evaluator batch timed out; resuming from binary statuses', flush=True)
            status(selected, 'running')
            time.sleep(30)


if __name__ == '__main__':
    main()
