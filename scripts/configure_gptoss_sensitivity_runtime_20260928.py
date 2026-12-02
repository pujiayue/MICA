#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')


def main():
    original = yaml.safe_load((ROOT / 'frozen/reference_config.yaml').read_text())
    manifest = {'compiler': {'VLLM_USE_AOT_COMPILE': '0'}, 'configs': {}}
    for gpu in range(8):
        cfg = json.loads(json.dumps(original))
        for role, values in cfg['llm'].items():
            values['base_url'] = f'http://127.0.0.1:{8100 + gpu}/v1'
            assert {k: v for k, v in values.items() if k != 'base_url'} == {
                k: v for k, v in original['llm'][role].items() if k != 'base_url'}
        cfg['probes']['attn_hook_server_url'] = 'http://127.0.0.1:8211'
        cfg['probes']['hs_hook_server_url'] = 'http://127.0.0.1:8212'
        cfg['probes']['hook_dir'] = str(ROOT / 'runtime_hooks' / f'gpu{gpu}')
        cfg['logging']['dir'] = str(ROOT / 'runtime_logs' / f'gpu{gpu}')
        cfg['paths'].update(traj_dir=str(ROOT / 'frozen/trajectories'),
                            skills_dir=str(ROOT / 'frozen/skills'),
                            memory_dir=str(ROOT / 'frozen/memory'),
                            eval_dir=str(ROOT / 'runtime_evaluation' / f'gpu{gpu}'))
        p = ROOT / 'configs' / f'gpu{gpu}.yaml'
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        manifest['configs'][str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (ROOT / 'runtime_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('8 runtime configs checked: all LLM settings identical except endpoint routing')


if __name__ == '__main__':
    main()
