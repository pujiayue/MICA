#!/usr/bin/env python3
"""Pin historical k=3 / 500-step official results and match its feedback policy."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')
PAIR = Path('/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915')
CODE = Path('/root/MICA/code_ready')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    original = CODE / 'mica/evaluation/localized_redo.py.before_l1_guard_20260923'
    patched = ROOT / 'patches/localized_redo_historical.py'
    def function(p, name):
        return ast.dump(next(node for node in ast.parse(p.read_text()).body
                            if isinstance(node, ast.FunctionDef) and node.name == name))
    assert function(original, 'compose_redo_feedback') == function(patched, 'compose_redo_feedback')
    shutil.copy2(patched, ROOT / 'code/mica/evaluation/localized_redo.py')
    expected = set(json.loads((ROOT / 'frozen/test_unresolved.json').read_text()))
    reference = ROOT / 'historical_k3'
    reference.mkdir(exist_ok=True)
    manifest = {'top_k': 3, 'act_max_iterations': 500, 'max_rounds': 3,
                'reuse_for': ['topk_curve_k3', 'act_step_curve_500'], 'arms': {}}
    for arm in ('agentracer', 'llmjudge'):
        source = PAIR / f'l1_{arm}/official_eval'
        model = f'gptoss20b-paired-l1-{arm}-test106'
        status_dir = source / 'evaluation/models' / model / 'status'
        states = {p.stem: json.loads(p.read_text()) for p in status_dir.glob('*.json')}
        assert set(states) == expected
        assert all(row['status'] in ('resolved', 'unresolved') for row in states.values())
        out = reference / arm
        out.mkdir(exist_ok=True)
        shutil.copytree(status_dir, out / 'status', dirs_exist_ok=True)
        pred = source / 'predictions' / model / 'predictions.jsonl'
        shutil.copy2(pred, out / 'predictions.jsonl')
        resolved = sum(row['status'] == 'resolved' for row in states.values())
        manifest['arms'][arm] = {
            'source': str(source), 'model': model, 'completed': len(states),
            'resolved': resolved, 'unresolved': len(states)-resolved,
            'predictions_sha256': sha(pred), 'test150_net_resolved': 44+resolved,
            'status_sha256': {p.name: sha(p) for p in status_dir.glob('*.json')},
        }
    (reference / 'reference_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    historical_protocol = json.loads((PAIR / 'PAIRED_PROTOCOL.json').read_text())
    shutil.copy2(PAIR / 'PAIRED_PROTOCOL.json', reference / 'PAIRED_PROTOCOL.json')
    for old in historical_protocol['inputs']:
        assert sha(Path(old['path'])) == old['sha256'], old['path']
    protocol_path = ROOT / 'protocol.json'
    if not (ROOT / 'protocol.initial.json').exists():
        shutil.copy2(protocol_path, ROOT / 'protocol.initial.json')
    protocol = json.loads(protocol_path.read_text())
    protocol.update(top_k_values=[1, 5], historical_top_k_reference=3,
                    act_max_iteration_levels=[300, 400, 500],
                    budget_parameter='act_max_iterations', max_rounds=3,
                    retrain_skills=False,
                    feedback_policy='calibrated_task_summary_v1 (historical 1900-character cap)',
                    budget_300_500='300/400/500 are Act steps; 500/k3 reference reused; full per-cell regeneration at changed budgets',
                    historical_reference=str(reference / 'reference_manifest.json'))
    key = 'mica/evaluation/localized_redo.py'
    protocol['code_sha256'][key] = sha(ROOT / 'code' / key)
    protocol_path.write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps({a: d['resolved'] for a,d in manifest['arms'].items()}))
    print('historical input hashes match; compose_redo_feedback AST identical; frozen skills unchanged')


if __name__ == '__main__':
    main()
