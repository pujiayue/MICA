#!/usr/bin/env python3
"""Freeze a single-variable GPTOSS L1 skills top-k study."""
import hashlib
import json
from pathlib import Path
import shutil
import yaml

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')
CODE = Path('/root/MICA/code_ready')
SOURCE = Path('/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b')
TRAINED = Path('/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite')
STACK = Path('/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (ROOT / 'protocol.json').exists():
        raise RuntimeError('protocol already frozen; refuse overwrite')
    snapshot = ROOT / 'code'
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ('mica', 'scripts', 'knowledge_base', 'configs'):
        shutil.copytree(CODE / name, snapshot / name, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    for name in ('integrations', 'third_party', 'data', 'docs', 'config.yaml'):
        (snapshot / name).symlink_to(CODE / name)
    patches = ROOT / 'patches'
    for src, dst in [('run_ca_rewind_loop.py', 'scripts/run_ca_rewind_loop.py'),
                     ('frozen_skill_retriever.py', 'mica/critical_agent/frozen_skill_retriever.py'),
                     ('localized_redo.py', 'mica/evaluation/localized_redo.py')]:
        shutil.copy2(patches / src, snapshot / dst)
    frozen = ROOT / 'frozen'
    frozen.mkdir()
    for name in ('skills', 'memory'):
        shutil.copytree(TRAINED / name, frozen / name)
    shutil.copytree(SOURCE / 'frozen/trajectories', frozen / 'trajectories')
    for src, dst in [
        (SOURCE / 'frozen/test_unresolved.json', 'test_unresolved.json'),
        (SOURCE / 'frozen/diagnoses/agenttracer_v2.jsonl', 'agentracer.jsonl'),
        (SOURCE / 'frozen/diagnoses/llm_as_judge.jsonl', 'llmjudge.jsonl'),
        (STACK / 'new_l2_calibration/frozen_multisignal_gate.json', 'calibration.json'),
        (STACK / 'runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml', 'reference_config.yaml'),
        (CODE / 'data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt', 'test150.txt'),
    ]:
        shutil.copy2(src, frozen / dst)
    ids = json.loads((frozen / 'test_unresolved.json').read_text())
    full = (frozen / 'test150.txt').read_text().split()
    assert len(ids) == len(set(ids)) == 106 and len(full) == len(set(full)) == 150
    assert set(ids) <= set(full)
    config = yaml.safe_load((frozen / 'reference_config.yaml').read_text())
    assert config['llm']['act_agent']['act_max_iterations'] == 500
    assert config['llm']['act_agent']['temperature'] == 1.0
    configs = ROOT / 'configs'
    configs.mkdir()
    for gpu in range(8):
        c = json.loads(json.dumps(config))
        for role in c['llm'].values():
            role['base_url'] = f'http://127.0.0.1:{8100 + gpu}/v1'
        c['probes']['attn_hook_server_url'] = 'http://127.0.0.1:8211'
        c['probes']['hs_hook_server_url'] = 'http://127.0.0.1:8212'
        (configs / f'gpu{gpu}.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    protocol = {
        'model': 'GPTOSS-20B', 'dataset': 'SWE-bench Lite frozen test150',
        'method_cases': 106, 'baseline_resolved_inherited_for_l1': 44,
        'methods': ['L1-AgentTracer', 'L1-LLMJudge'], 'top_k_values': [1, 3, 5],
        'max_rounds': 3, 'act_max_iterations': 500,
        'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 8192,
        'condenser_max_size': 240, 'precision': 'mxfp4',
        'skill_min_similarity': 0.28, 'skills_frozen': True,
        'locator': 'reuse exact frozen pure-method localization',
        'reference_code': 'run_ca_rewind_loop.py (shared GPTOSS L1; not Qwen v5)',
        'only_method_variable': 'skill_retrieval_top_k',
        'feedback_budgets': 'unchanged; log retrieved and Act-visible skill counts separately',
        'generation': 'fresh independent generation of all 106 method-eligible cases per cell',
        'parallelism': '8 Act replicas; 2 isolated cases per GPU; real MI hooks on GPU6/7',
        'budget_300_500': 'pending max_rounds versus act_max_iterations clarification; no budget jobs launched',
        'inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in frozen.rglob('*') if p.is_file()},
        'code_sha256': {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob('*.py')
                        if not any(part in ('integrations', 'third_party', 'data', 'docs') for part in p.relative_to(snapshot).parts)},
    }
    (ROOT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps({k: v for k, v in protocol.items() if not k.endswith('sha256')}, indent=2))


if __name__ == '__main__':
    main()
