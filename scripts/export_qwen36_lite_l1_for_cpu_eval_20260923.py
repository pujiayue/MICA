#!/usr/bin/env python3
"""Freeze auditable Qwen3.6 SWE-Lite L1 predictions for CPU official eval.

Infrastructure/serving failures are excluded, not converted to empty patches.
Semantic completions with an empty patch remain eligible unresolved predictions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


CODE = Path('/new_disk4/jiayue_pu/MICA/code_ready')
DATA = Path('/new_disk1/jiayue_pu_data')
ROOT = DATA / 'mica_qwen36_lite_new_l1_20260922'
FROZEN = DATA / 'mica_frozen_act_recovery_20260826/qwen36_35b_a3b/swe_lite/unresolved.json'
OUT = ROOT / 'cpu_official_eval_export_20260923'
sys.path.insert(0, str(CODE / 'scripts'))
from follow_swebench_official_predictions import rewind_predictions  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def main() -> None:
    frozen = json.loads(FROZEN.read_text())
    if not isinstance(frozen, list) or len(frozen) != 64 or len(set(frozen)) != 64:
        raise RuntimeError('expected exactly 64 frozen Qwen3.6 Lite baseline failures')
    summary = {
        'dataset': 'SWE-bench_Lite',
        'scope': 'valid_generated_baseline_unresolved_subset_not_full_64',
        'frozen_select_path': str(FROZEN),
        'frozen_select_sha256': hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        'methods': {},
    }
    for method in ('agentracer', 'llm_judge'):
        model = f'qwen36-35b-a3b-new-l1-{method}-lite-valid'
        predictions = {}
        provenance = {}
        sources = sorted((ROOT / method).glob('**/generation/results.jsonl'))
        if not sources:
            raise RuntimeError(f'no generation ledgers for {method}')
        for source in sources:
            for task_id, row in rewind_predictions(source).items():
                if task_id not in frozen:
                    raise RuntimeError(f'{method}: unexpected task {task_id}')
                patch = str(row.get('model_patch') or '')
                digest = hashlib.sha256(patch.encode()).hexdigest()
                if task_id in predictions:
                    if provenance[task_id]['patch_sha256'] != digest:
                        raise RuntimeError(f'{method}: conflicting predictions for {task_id}')
                    continue
                predictions[task_id] = {
                    'instance_id': task_id,
                    'model_patch': patch,
                    'model_name_or_path': model,
                }
                provenance[task_id] = {
                    'instance_id': task_id,
                    'source_result': str(source),
                    'source_result_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'patch_sha256': digest,
                    'patch_bytes': len(patch.encode()),
                }
        selected = [task_id for task_id in frozen if task_id in predictions]
        method_root = OUT / model
        write_jsonl(method_root / 'predictions.jsonl', [predictions[task_id] for task_id in selected])
        write_jsonl(method_root / 'provenance.jsonl', [provenance[task_id] for task_id in selected])
        (method_root / 'select.txt').write_text('\n'.join(selected) + '\n')
        summary['methods'][method] = {
            'model_name_or_path': model,
            'selected': len(selected),
            'nonempty_patch': sum(bool(predictions[task_id]['model_patch'].strip()) for task_id in selected),
            'empty_patch': sum(not predictions[task_id]['model_patch'].strip() for task_id in selected),
            'not_eligible_ids': [task_id for task_id in frozen if task_id not in predictions],
            'source_ledgers': [str(path) for path in sources],
            'predictions_sha256': hashlib.sha256((method_root / 'predictions.jsonl').read_bytes()).hexdigest(),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({method: {key: value for key, value in details.items()
                               if key in ('selected', 'nonempty_patch', 'empty_patch')}
                      for method, details in summary['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
