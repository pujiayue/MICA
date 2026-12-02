#!/usr/bin/env python3
"""Assemble a label-blind L1-LLMJudge + pure-patch fallback test arm.

Selection uses only the frozen pure trajectory and L1's *own* validation
outcome. It never reads pure-method official test verdicts. Official grading
of the selected patch is a subsequent, separate step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

DATA = Path('/new_disk1/jiayue_pu_data')
PIPE = DATA / 'mica_new_verified_mini_matrix_20260917/qwen35_9b'
PURE = DATA / 'qwen35_9b_verified_mini50_pure_closure_20260917/merged_localization/llm_judge.jsonl'
L1 = PIPE / 'l1_jobs/llm_judge'
TEST_IDS = Path('/new_disk4/jiayue_pu/MICA/code_ready/data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt')
FROZEN = DATA / 'mica_frozen_act_qwen35_20260909/qwen35_9b/swe_verified/unresolved.json'
OUT = PIPE / 'l1_llmjudge_blind_pure_fallback_v1_20260920'


def read_rows(path: Path) -> dict[str, dict]:
    result = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row['task_id'] in result:
                raise RuntimeError(f'duplicate pure diagnosis {row["task_id"]}')
            result[row['task_id']] = row
    return result


def patch_from_trajectory(path: str) -> str:
    trajectory = Path(path)
    if not trajectory.is_file():
        return ''
    patch = ''
    for line in trajectory.read_text(errors='replace').splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get('record_type') == 'finish':
            patch = str(record.get('final_patch') or '')
    return patch


def last_pure_patch(row: dict) -> tuple[str, str, int]:
    # Identical patch extraction order to the frozen pure method's official
    # prediction exporter. Do not inspect final_success or official status.
    for round_row in reversed(row.get('rounds') or []):
        source = str(round_row.get('new_trajectory_path') or '')
        if source and source != '(dry-run)':
            patch = patch_from_trajectory(source)
            if patch.strip():
                return patch, source, int(round_row.get('round_num') or 0)
    return '', '', 0


def last_native_success_patch(row: dict) -> tuple[str, str, int]:
    for round_row in reversed(row.get('rounds') or []):
        if round_row.get('rewind_success') is not True:
            continue
        source = str(round_row.get('new_trajectory_path') or '')
        patch = patch_from_trajectory(source)
        if patch.strip():
            return patch, source, int(round_row.get('round_num') or 0)
    return '', '', 0


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(content)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    test_ids = set(TEST_IDS.read_text().split())
    unresolved = json.loads(FROZEN.read_text())
    if len(test_ids) != 50 or len(unresolved) != 34 or not set(unresolved) <= test_ids:
        raise RuntimeError('frozen SWE-Verified mini50 denominator changed')
    pure = read_rows(PURE)
    if set(pure) != set(unresolved):
        raise RuntimeError('pure localization coverage mismatch')
    predictions = []
    manifest = []
    for task in unresolved:
        complete = L1 / task / 'complete.json'
        if not complete.is_file():
            if args.require_all:
                raise RuntimeError(f'missing L1 case: {task}')
            continue
        l1 = json.loads(complete.read_text())['result']
        if (l1.get('task_id') != task or l1.get('method_id') != 'L1-LLMJudge'
                or l1.get('localization_reused') is not True
                or not (l1.get('localization_result') or {}).get('trajectory_digest')
                or l1.get('validation_protocol') != 'official_testspec_buildkit_v2'):
            raise RuntimeError(f'invalid paired L1 source: {task}')
        source = pure[task]
        if source.get('task_id') != task or source.get('feedback_model') != 'Qwen3.5-9B':
            raise RuntimeError(f'cross-model pure source: {task}')
        pure_patch, pure_path, pure_round = last_pure_patch(source)
        native_patch, native_path, native_round = last_native_success_patch(l1)
        native_selected = bool(l1.get('final_success')) and not bool(
            l1.get('pure_success_fallback_used')) and bool(native_patch.strip())
        if native_selected:
            selected_patch, selected_path, selected_round, selected_branch = (
                native_patch, native_path, native_round, 'mi_skills_native')
        else:
            selected_patch, selected_path, selected_round, selected_branch = (
                pure_patch, pure_path, pure_round, 'pure_patch_fallback')
        predictions.append({
            'instance_id': task, 'model_patch': selected_patch,
            'model_name_or_path': 'Qwen3.5-9B-L1-LLMJudge-blind-pure-fallback-v1',
        })
        manifest.append({
            'task_id': task,
            'selected_branch': selected_branch,
            'selected_source_trajectory': selected_path,
            'selected_round': selected_round,
            'selected_patch_sha256': hashlib.sha256(selected_patch.encode()).hexdigest(),
            'selected_patch_nonempty': bool(selected_patch.strip()),
            'pure_source_trajectory': pure_path,
            'pure_patch_sha256': hashlib.sha256(pure_patch.encode()).hexdigest(),
            'pure_patch_nonempty': bool(pure_patch.strip()),
            'l1_native_final_success': bool(l1.get('final_success')),
            'l1_native_success_patch_available': bool(native_patch.strip()),
            'l1_existing_pure_fallback_used': bool(l1.get('pure_success_fallback_used')),
            'l1_localization_immutable_digest': l1.get('localization_immutable_digest'),
            'mi_doc_ids': l1.get('mi_doc_ids') or [],
            'retrieved_skill_ids': l1.get('retrieved_skill_ids') or [],
        })
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write(OUT / 'selected.txt', ''.join(row['instance_id'] + '\n' for row in predictions))
    atomic_write(OUT / 'predictions.jsonl', ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in predictions))
    atomic_write(OUT / 'selection_manifest.json', json.dumps({
        'protocol': 'L1-LLMJudge + label-blind pure-patch fallback v1',
        'dataset': 'SWE-Verified-mini50',
        'test_total': 50,
        'baseline_resolved_frozen': 16,
        'baseline_unresolved_total': 34,
        'selected_count': len(predictions),
        'test_labels_used_for_selection': False,
        'pure_internal_final_success_used_for_selection': False,
        'pure_official_verdicts_read': False,
        'selection_rule': 'validated native MI/skills patch if available; otherwise the pure method\'s last submitted patch',
        'historical_l1_results_modified': False,
        'created_at': time.time(),
        'cases': manifest,
    }, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'selected_count': len(predictions), 'total': 34,
                      'native': sum(x['selected_branch'] == 'mi_skills_native' for x in manifest),
                      'pure_fallback': sum(x['selected_branch'] == 'pure_patch_fallback' for x in manifest),
                      'out': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
