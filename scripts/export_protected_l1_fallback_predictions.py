#!/usr/bin/env python3
"""Export a separately named, test-label-blind protected L1 variant.

If L1's existing in-run validation did not succeed, retain the matching pure
method patch when it is nonempty. Never inspect either method's official eval
status while selecting a patch. Original L1 predictions remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_ids(path: Path) -> list[str]:
    if path.suffix == '.json':
        values = json.loads(path.read_text())
    else:
        values = path.read_text().split()
    if not isinstance(values, list) or not values or len(values) != len(set(values)):
        raise ValueError('task selection must be a nonempty unique list')
    return [str(value) for value in values]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def indexed(rows: list[dict], key: str, ids: list[str]) -> dict[str, dict]:
    result = {str(row[key]): row for row in rows}
    if len(rows) != len(ids) or set(result) != set(ids):
        raise ValueError(f'{key} does not cover the same frozen case IDs')
    return result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-ids', type=Path, required=True)
    parser.add_argument('--pure-predictions', type=Path, required=True)
    parser.add_argument('--l1-predictions', type=Path, required=True)
    parser.add_argument('--l1-results', type=Path, required=True)
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    ids = read_ids(args.task_ids)
    pure = indexed(read_jsonl(args.pure_predictions), 'instance_id', ids)
    l1 = indexed(read_jsonl(args.l1_predictions), 'instance_id', ids)
    results = indexed(read_jsonl(args.l1_results), 'task_id', ids)
    predictions = []
    provenance = []
    for task_id in ids:
        pure_patch = str(pure[task_id].get('model_patch') or '')
        l1_patch = str(l1[task_id].get('model_patch') or '')
        l1_success = results[task_id].get('final_success') is True
        fallback = not l1_success and bool(pure_patch.strip())
        patch = pure_patch if fallback else l1_patch
        if not patch.strip():
            raise ValueError(f'no nonempty selected patch for {task_id}')
        predictions.append({
            'instance_id': task_id,
            'model_patch': patch,
            'model_name_or_path': args.model_name,
        })
        provenance.append({
            'instance_id': task_id,
            'selected_source': 'pure_method_patch' if fallback else 'l1_patch',
            'selection_reason': (
                'l1_in_run_validation_failed_pure_patch_nonempty' if fallback
                else 'l1_in_run_validation_succeeded' if l1_success
                else 'pure_patch_empty_keep_l1_patch'
            ),
            'l1_final_success': l1_success,
            'l1_failure_reason': results[task_id].get('final_failure_reason'),
            'selected_patch_sha256': hashlib.sha256(patch.encode()).hexdigest(),
            'pure_patch_sha256': hashlib.sha256(pure_patch.encode()).hexdigest(),
            'l1_patch_sha256': hashlib.sha256(l1_patch.encode()).hexdigest(),
        })
    write_jsonl(args.output_dir / 'predictions.jsonl', predictions)
    write_jsonl(args.output_dir / 'provenance.jsonl', provenance)
    manifest = {
        'model_name_or_path': args.model_name,
        'scope': 'protected_l1_variant_not_original_l1',
        'selection_policy': 'use L1 if existing in-run validation succeeded; otherwise use nonempty matching pure patch',
        'official_eval_labels_used_for_selection': False,
        'case_count': len(ids),
        'pure_fallback_count': sum(row['selected_source'] == 'pure_method_patch' for row in provenance),
        'l1_count': sum(row['selected_source'] == 'l1_patch' for row in provenance),
        'input_sha256': {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.task_ids, args.pure_predictions, args.l1_predictions, args.l1_results)
        },
        'predictions_sha256': hashlib.sha256((args.output_dir / 'predictions.jsonl').read_bytes()).hexdigest(),
    }
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: manifest[key] for key in ('case_count', 'pure_fallback_count', 'l1_count')}, indent=2))


if __name__ == '__main__':
    main()
