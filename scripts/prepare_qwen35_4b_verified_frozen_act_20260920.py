#!/usr/bin/env python3
"""Freeze Qwen3.5-4B Verified mini50 baseline verdicts and same-run histories."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

ROOT = Path('/new_disk4/jiayue_pu/MICA')
PROJECT = ROOT / 'mica_project'
DATA = Path('/new_disk1/jiayue_pu_data')
SOURCE = PROJECT / 'scripts/prepare_qwen35_frozen_act_bundle_20260909.py'
BASE = DATA / 'qwen35_4b_swe_verified_full500_20260907'
EVAL = BASE / 'eval/verified_official'
GENERATION = BASE / 'outputs/verified'
SELECT = PROJECT / 'data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt'
TASKS = PROJECT / 'data/swebench_verified_tasks.json'
TARGET = DATA / 'mica_frozen_act_qwen35_4b_20260920/qwen35_4b/swe_verified'
MODEL = 'openai/Qwen3.5-4B'


def main() -> None:
    spec = importlib.util.spec_from_file_location('qwen35_bundle_helpers', SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load {SOURCE}')
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    selected = SELECT.read_text().split()
    if len(selected) != 50 or len(set(selected)) != 50:
        raise RuntimeError('Verified mini50 split is not exactly 50 unique cases')

    if TARGET.exists():
        manifest = json.loads((TARGET / 'frozen_manifest.json').read_text())
        if not (manifest.get('frozen') and manifest.get('model') == 'qwen35_4b'
                and manifest.get('selected_ids_sha256') == helpers.ids_hash(selected)
                and (TARGET / '.frozen_act_bundle_complete').exists()):
            raise RuntimeError('existing target fails frozen identity validation')
        for task_id, digest in manifest['trajectory_sha256'].items():
            paths = list((TARGET / 'trajectories').glob(f'{task_id}_*.jsonl'))
            if len(paths) != 1 or helpers.file_hash(paths[0]) != digest \
                    or helpers.trajectory_model(paths[0]) != MODEL:
                raise RuntimeError(f'existing trajectory fails hash/model validation: {task_id}')
        print(TARGET / 'frozen_manifest.json')
        return

    statuses = {task_id: helpers.binary_source([EVAL], task_id) for task_id in selected}
    missing = [task_id for task_id, value in statuses.items() if value is None]
    if missing:
        raise RuntimeError(f'mini50 official binary gate failed: {missing}')
    stage = TARGET.with_name(f'.{TARGET.name}.staging.{os.getpid()}')
    if stage.exists():
        raise RuntimeError(f'staging path already exists: {stage}')
    initial_eval = stage / 'initial_eval'
    trajectories = stage / 'trajectories'
    initial_eval.mkdir(parents=True)
    trajectories.mkdir()
    unresolved: list[str] = []
    history_sources: dict[str, object] = {}
    status_sources: dict[str, str] = {}
    for task_id in selected:
        status, source = statuses[task_id]
        case = initial_eval / helpers.safe_id(task_id)
        case.mkdir()
        shutil.copy2(source, case / 'status.json')
        status_sources[task_id] = str(source)
        if status == 'unresolved':
            unresolved.append(task_id)
            evidence = helpers.materialize_prediction(
                [EVAL], GENERATION, task_id, case / 'prediction.jsonl')
            if not evidence:
                raise RuntimeError(f'same-model baseline history unavailable: {task_id}')
            history_sources[task_id] = evidence

    exporter = helpers.load_exporter()
    exporter.EVAL_ROOT = initial_eval
    tasks = {row['instance_id']: row for row in json.loads(TASKS.read_text())}
    written = {}
    for task_id in unresolved:
        path = exporter.convert_one(
            task_id, trajectories, tasks[task_id], 'unresolved', model=MODEL)
        if helpers.trajectory_model(path) != MODEL:
            raise RuntimeError(f'trajectory provenance mismatch: {task_id}')
        written[task_id] = path
    if len(written) != len(unresolved):
        raise RuntimeError('trajectory coverage mismatch')
    (stage / 'unresolved.json').write_text(json.dumps(unresolved, indent=2) + '\n')
    manifest = {
        'schema_version': 1,
        'protocol_id': 'skills_train_mini50_protocol_20260824',
        'model': 'qwen35_4b', 'trajectory_model': MODEL,
        'dataset': 'swe_verified', 'frozen': True,
        'selected_count': len(selected),
        'selected_ids_sha256': helpers.ids_hash(selected),
        'resolved_count': len(selected) - len(unresolved),
        'unresolved_count': len(unresolved),
        'unresolved_ids_sha256': helpers.ids_hash(unresolved),
        'trajectory_count': len(written),
        'trajectory_sha256': {task_id: helpers.file_hash(path)
                              for task_id, path in written.items()},
        'status_evidence': status_sources,
        'history_evidence': history_sources,
        'cross_model_sources_allowed': False,
        'test_regeneration': False,
    }
    (stage / 'frozen_manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (stage / '.frozen_act_bundle_complete').touch()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, TARGET)
    print(TARGET / 'frozen_manifest.json')


if __name__ == '__main__':
    main()
