import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('l3_deployment', ROOT/'scripts/yingboyun_l3_pre_case.py')
deployment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deployment)


def test_pre_case_shards_preserve_generation_settings(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'run_formal_mica_online_swe_20260826',
                        SimpleNamespace(build_l3=lambda _: SimpleNamespace(_max_experiences=3, _max_chars=4000)))
    trained = tmp_path/'trained'
    (trained/'l1_experience').mkdir(parents=True)
    (trained/'l1_experience/frozen_manifest.json').write_text(json.dumps({
        'source_task_ids':['train-only'], 'library_sha256':'abc', 'experience_count':2,
    }))
    select = tmp_path/'test150.txt'
    selected = [f'case-{i}' for i in range(150)]
    select.write_text('\n'.join(selected)+'\n')
    config = tmp_path/'config.yaml'
    act = {'model':'openai/test', 'base_url':'http://old', 'temperature':1.0,
           'top_p':0.95, 'act_max_iterations':500, 'api_key':'test-key'}
    config.write_text(yaml.safe_dump({'llm':{'act_agent':act}}))
    deployment.prepare(tmp_path, 'test', trained, select, config)
    seen = set()
    for lane in range(4):
        lane_root = tmp_path/f'l3_pre_case/lane{lane}'
        ids = set((lane_root/'select.txt').read_text().split())
        assert not seen & ids
        seen |= ids
        actual = yaml.safe_load((lane_root/'config.yaml').read_text())['llm']['act_agent']
        assert actual.pop('base_url') == f'http://127.0.0.1:{8000+lane%2}/v1'
        assert actual == {k:v for k,v in act.items() if k!='base_url'}
    assert seen == set(selected)
    identity = json.loads((tmp_path/'l3_pre_case/METHOD_IDENTITY.json').read_text())
    assert identity['method_id']=='L3'
    assert identity['online_mi'] is False
    assert identity['locator'] is None
    assert identity['rewind'] is False
    deployment.prepare(tmp_path, 'test', trained, select, config)  # idempotent
    act['temperature']=0.0
    config.write_text(yaml.safe_dump({'llm':{'act_agent':act}}))
    with pytest.raises(RuntimeError, match='frozen L3 artifact'):
        deployment.prepare(tmp_path, 'test', trained, select, config)


def test_only_two_act_replicas_no_hook_services():
    for gpu in (0, 1):
        cmd = deployment.server_command('/root/data/gpt-oss-20b', 8000+gpu)
        assert cmd[1:3]==['serve', '/root/data/gpt-oss-20b']
        assert cmd[cmd.index('--port')+1]==str(8000+gpu)
        assert cmd[cmd.index('--max-num-seqs')+1]=='2'
        assert 'hookllm_server' not in ' '.join(cmd)


def test_legacy_launcher_cannot_restart_composed_l3():
    source = (ROOT/'scripts/launch_new_l3_fallback_arm.sh').read_text()
    assert source.index('exit 2') < source.index('MODEL=')


def test_transport_repairs_only_registered_names_without_mutating_raw_response():
    from mica.act_agent.tool_name_compat import repair_response
    raw = SimpleNamespace(message=SimpleNamespace(tool_calls=[
        SimpleNamespace(name='file_editor<|channel|>commentary'),
        SimpleNamespace(name='unknown<|channel|>commentary'),
    ]))
    fixed = repair_response(raw, [SimpleNamespace(name='file_editor')])
    assert fixed.message.tool_calls[0].name == 'file_editor'
    assert raw.message.tool_calls[0].name == 'file_editor<|channel|>commentary'
    assert fixed.message.tool_calls[1].name == 'unknown<|channel|>commentary'


def test_empty_patch_alone_is_not_transport_failure():
    audit_spec = importlib.util.spec_from_file_location('audit_l3_transport', ROOT/'scripts/audit_l3_tool_transport.py')
    audit = importlib.util.module_from_spec(audit_spec)
    audit_spec.loader.exec_module(audit)
    log = ("[1/38] L3 swe_lite case-one\nGit patch is empty\n"
           "[2/38] L3 swe_lite case-two\nTool 'file_editor<|channel|>commentary' not found\n")
    assert audit.affected_cases(log) == {'case-two'}
