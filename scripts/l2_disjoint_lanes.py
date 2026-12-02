"""Two non-overlapping case lanes per Act GPU; no algorithm changes."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ARMS = (('new_l2_agentracer', 8000), ('new_l2_llm_judge', 8020))


def partition(ids, index, count=2):
    if count < 1 or not 0 <= index < count or len(ids) != len(set(ids)):
        raise ValueError('invalid or overlapping worker partition')
    return ids[index::count]


def rows(path):
    if not path.exists():
        return []
    data = path.read_text()
    lines = data.splitlines(keepends=True)
    # A live worker may still be writing its last record. Only merge committed
    # newline-terminated records; malformed completed records are an error.
    return [json.loads(line) for line in lines if line.strip() and line.endswith('\n')]


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.%s.tmp' % os.getpid())
    temp.write_text(text)
    temp.replace(path)


def alive(pidfile):
    if not pidfile.exists():
        return False
    pid = int(pidfile.read_text())
    stat = Path('/proc/%s/stat' % pid)
    return stat.exists() and stat.read_text().split(') ', 1)[1].split()[0] != 'Z'


def prepare(root, selected, config_path):
    root = Path(root)
    config = config_path.read_text()
    assert len(selected) == 150 and len(set(selected)) == 150
    manifest = {'selected': selected, 'worker_count_per_gpu': 2,
                'config_sha256': hashlib.sha256(config.encode()).hexdigest(),
                'gpu0': 'new_l2_agentracer', 'gpu1': 'new_l2_llm_judge',
                'exclusion': 'case ownership; inference may batch concurrently'}
    marker = root / 'DISJOINT_LANES.json'
    if marker.exists():
        if json.loads(marker.read_text()) != manifest:
            raise RuntimeError('frozen lane configuration changed')
        for arm, port in ARMS:
            expected_config = config.replace('http://127.0.0.1:8000/v1', f'http://127.0.0.1:{port}/v1')
            for lane in (0, 1):
                lane_root = root / arm / 'lanes' / f'lane{lane}'
                if json.loads((lane_root/'owned_cases.json').read_text()) != partition(selected, lane):
                    raise RuntimeError('lane ownership changed')
                if (lane_root/'runtime_config.yaml').read_text() != expected_config:
                    raise RuntimeError('lane model/configuration changed')
        return True
    if any(alive(root/arm/'worker.pid') for arm, _ in ARMS):
        return False  # Legacy workers must commit and exit before seeding.
    for arm, port in ARMS:
        path = root/arm
        source = path/'generation/results.jsonl'
        history = rows(source)
        if source.exists() and source.read_text() and not source.read_text().endswith('\n'):
            raise RuntimeError('legacy journal has an uncommitted tail; refusing migration')
        if any(row.get('task_id') not in selected for row in history):
            raise RuntimeError('legacy journal contains cases outside test150')
        backup = path/'pre_lanes.results.jsonl'
        if source.exists() and not backup.exists():
            shutil.copy2(source, backup)
        for lane in (0, 1):
            lane_root = path/'lanes'/f'lane{lane}'
            owned = partition(selected, lane)
            atomic(lane_root/'owned_cases.json', json.dumps(owned, indent=2)+'\n')
            atomic(lane_root/'runtime_config.yaml', config.replace(
                'http://127.0.0.1:8000/v1', f'http://127.0.0.1:{port}/v1'))
            journal = lane_root/'generation/results.jsonl'
            seeded = ''.join(json.dumps(x, sort_keys=True)+'\n' for x in history if x['task_id'] in owned)
            if journal.exists():
                if journal.read_text() != seeded:
                    raise RuntimeError('unexpected existing lane journal before migration commit')
            else:
                atomic(journal, seeded)
    atomic(marker, json.dumps(manifest, indent=2)+'\n')
    return True


def merge(root, selected, model_names=None):
    for arm, _ in ARMS:
        history = []
        for lane in (0, 1):
            owned = set(partition(selected, lane))
            lane_rows = rows(root/arm/'lanes'/f'lane{lane}'/'generation/results.jsonl')
            if any(row.get('task_id') not in owned for row in lane_rows):
                raise RuntimeError('lane wrote a case owned by another worker')
            history.extend(lane_rows)
        atomic(root/arm/'generation/results.jsonl', ''.join(json.dumps(x, sort_keys=True)+'\n' for x in history))
        latest = {row['task_id']: row for row in history}
        backend = 'agentracer' if arm == 'new_l2_agentracer' else 'llmjudge'
        model_name = (model_names[arm] if model_names else
                      f'gptoss20b-new-l2-{backend}-test150-repaired-v2')
        predictions = [{'instance_id': case, 'model_patch': str(row.get('final_patch') or ''),
                        'model_name_or_path': model_name}
                       for case, row in sorted(latest.items())
                       if row.get('generation_complete') is True]
        atomic(root/arm/'generation/predictions.jsonl', ''.join(json.dumps(x, sort_keys=True)+'\n' for x in predictions))
        atomic(root/arm/'generation/LANE_MERGE_STATUS.json', json.dumps({
            'worker_count': 2, 'expected_count': len(selected),
            'generation_complete': len(predictions), 'model_name': model_name}, indent=2)+'\n')
