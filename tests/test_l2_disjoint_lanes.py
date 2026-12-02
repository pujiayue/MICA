import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('lanes_under_test', Path(__file__).parents[1]/'scripts/l2_disjoint_lanes.py')
lanes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lanes)


def fixture(tmp_path):
    selected = [f'case-{i}' for i in range(150)]
    config = tmp_path/'runtime_config.yaml'
    config.write_text('base_url: http://127.0.0.1:8000/v1\ntemperature: 1.0\nmax_iterations: 500\n')
    records = [dict(task_id='case-0', final_patch='', generation_complete=False),
               dict(task_id='case-1', final_patch='patch', generation_complete=True),
               dict(task_id='case-0', final_patch='new patch', generation_complete=True)]
    for arm, _ in lanes.ARMS:
        lanes.atomic(tmp_path/arm/'generation/results.jsonl', ''.join(json.dumps(x)+'\n' for x in records))
    return selected, config, records


def test_partition_disjoint_complete():
    ids = list(range(150))
    a, b = lanes.partition(ids, 0), lanes.partition(ids, 1)
    assert len(a) == len(b) == 75
    assert not set(a) & set(b)
    assert set(a) | set(b) == set(ids)
    with pytest.raises(ValueError): lanes.partition(ids, 2)
    with pytest.raises(ValueError): lanes.partition([1, 1], 0)


def test_history_preserved_transport_only_and_idempotent(tmp_path):
    ids, config, original = fixture(tmp_path)
    assert lanes.prepare(tmp_path, ids, config)
    assert lanes.prepare(tmp_path, ids, config)
    lanes.merge(tmp_path, ids)
    for arm, port in lanes.ARMS:
        assert lanes.rows(tmp_path/arm/'pre_lanes.results.jsonl') == original
        actual = lanes.rows(tmp_path/arm/'generation/results.jsonl')
        assert [x for x in actual if x['task_id']=='case-0'] == [original[0], original[2]]
        assert len(actual) == 3
        predictions = lanes.rows(tmp_path/arm/'generation/predictions.jsonl')
        assert len(predictions) == 2
        assert predictions[0]['instance_id'] == 'case-0'
        assert predictions[0]['model_patch'] == 'new patch'
        assert predictions[0]['model_name_or_path'].endswith('-test150-repaired-v2')
        for lane in (0, 1):
            path = tmp_path/arm/'lanes'/f'lane{lane}'
            assert (path/'runtime_config.yaml').read_text() == config.read_text().replace(':8000/', f':{port}/')


def test_merge_rejects_cross_lane_case(tmp_path):
    ids, config, _ = fixture(tmp_path)
    lanes.prepare(tmp_path, ids, config)
    p = tmp_path/'new_l2_agentracer/lanes/lane1/generation/results.jsonl'
    with p.open('a') as f: f.write(json.dumps({'task_id': 'case-0'})+'\n')
    with pytest.raises(RuntimeError, match='owned by another'):
        lanes.merge(tmp_path, ids)


def test_no_migration_while_legacy_worker_alive(tmp_path, monkeypatch):
    ids, config, _ = fixture(tmp_path)
    monkeypatch.setattr(lanes, 'alive', lambda _: True)
    assert not lanes.prepare(tmp_path, ids, config)
    assert not (tmp_path/'DISJOINT_LANES.json').exists()


def test_partial_last_write_not_merged_and_frozen_config_checked(tmp_path):
    ids, config, _ = fixture(tmp_path)
    lanes.prepare(tmp_path, ids, config)
    p = tmp_path/'new_l2_agentracer/lanes/lane0/generation/results.jsonl'
    with p.open('a') as f: f.write('{"task_id":')
    assert len(lanes.rows(p)) == 2
    p = tmp_path/'new_l2_llm_judge/lanes/lane1/runtime_config.yaml'
    p.write_text(p.read_text().replace('1.0', '0.0'))
    with pytest.raises(RuntimeError, match='configuration changed'):
        lanes.prepare(tmp_path, ids, config)


def test_both_act_replicas_keep_generation_server_settings():
    text = (Path(__file__).parents[1]/'scripts/supervise_yingboyun_gptoss_services.sh').read_text()
    block = text.split('CURRENT_PHASE=starting_gpu1_act')[1].split('\n  fi', 1)[0]
    for flag in ['--max-model-len 131072', '--max-num-seqs "$ACT_MAX_NUM_SEQS"',
                 '--enable-prefix-caching --seed 20260727', '--tool-call-parser openai',
                 '--reasoning-parser openai_gptoss', '--gpu-memory-utilization 0.42']:
        assert flag in block


def test_qwen_merge_keeps_qwen_model_names(tmp_path):
    ids, config, _ = fixture(tmp_path)
    lanes.prepare(tmp_path, ids, config)
    names = {'new_l2_agentracer': 'qwen35-4b-new-l2-agentracer-test150',
             'new_l2_llm_judge': 'qwen35-4b-new-l2-llmjudge-test150'}
    lanes.merge(tmp_path, ids, names)
    for arm, expected in names.items():
        assert {x['model_name_or_path'] for x in lanes.rows(tmp_path/arm/'generation/predictions.jsonl')} == {expected}


def test_qwen_l1_two_shards_per_physical_endpoint(tmp_path, monkeypatch):
    path = Path(__file__).parents[1]/'scripts/supervise_yingboyun_two_model_new_mica_sequence.py'
    spec = importlib.util.spec_from_file_location('queue_under_test', path)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    monkeypatch.setattr(queue, 'QBASE', tmp_path)
    selected = tmp_path/'unresolved.json'
    selected.write_text(json.dumps(['a', 'b', 'c', 'd']))
    monkeypatch.setattr(queue, 'QUNRES', selected)
    config = tmp_path/'runtime_stack/runtime/qwen35-4b-swe-lite-formal.yaml'
    lanes.atomic(config, 'base_url: http://127.0.0.1:8000/v1\ntemperature: 1.0\n')
    launches = []
    monkeypatch.setattr(queue, 'spawn', lambda *a, **k: launches.append(a[2]))
    monkeypatch.setattr(queue, 'call', lambda *a, **k: True)
    queue.ensure_qwen_l1()
    assert len(launches) == 4
    for backend, port in [('agentracer', 8000), ('llmjudge', 8020)]:
        root = tmp_path/'new_l1_tasks'
        assert (root/f'{backend}_runtime_config.yaml').read_text() == config.read_text().replace(':8000/', f':{port}/')
        a = set(json.loads((root/f'{backend}_lane0.json').read_text()))
        b = set(json.loads((root/f'{backend}_lane1.json').read_text()))
        assert not a & b and a | b == {'a', 'b', 'c', 'd'}


def test_qwen_replica_preserves_model_specific_flags():
    text = (Path(__file__).parents[1]/'scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh').read_text()
    block = text.split('CURRENT_PHASE=starting_gpu1_act')[1].split('\n  fi', 1)[0]
    for flag in ['--tool-call-parser qwen3_coder', '--reasoning-parser qwen3',
                 '--language-model-only', '--mamba-cache-mode align',
                 '--max-model-len 131072', '--max-num-seqs "$ACT_MAX_NUM_SEQS"', '--seed 20260727']:
        assert flag in block
