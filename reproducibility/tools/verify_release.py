"""Check table totals, frozen split membership, and every cited archive file."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from analyze import REPO, LOGS, OUT, ROOT, ABLATION, load
from release_tables import PAPER, tables, verify_invariants


def read(name):
    with (OUT/f'{name}.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify():
    known_logs = set()
    official_manifest = REPO/'data/official_experiments/sources.csv'
    with official_manifest.open(newline='') as stream:
        official_sources = {row['path']: row for row in csv.DictReader(stream)}
    with (LOGS/'SHA256SUMS.csv').open(newline='') as stream:
        for item in csv.DictReader(stream):
            path = LOGS/item['path']
            with path.open('rb') as w:
                assert hashlib.file_digest(w,'sha256').hexdigest()==item['sha256'], path
            assert path.stat().st_size==int(item['bytes']),path
            known_logs.add(item['path'])
            if item['path'] in official_sources:
                assert item == official_sources[item['path']], item['path']
    assert official_sources.keys() <= known_logs

    raw = load(ROOT/ABLATION/'FINAL_RESULTS_20261011.json')['cells']
    for r in read('ablation_summary'):
        orig = raw[r['cell']]
        for k in ['resolved','unresolved']:
            assert int(r[k])==orig[k], r
        assert int(r['target'])==orig['generation_terminal'],r

    cases = defaultdict(list)
    for r in read('benchmark_case_outcomes'):
        if r['in_scope']=='True':
            cases[(r['dataset'],r['model'],r['method'],r['cohort'])].append(r)
    for r in read('benchmark_summary'):
        group = cases[(r['dataset'],r['model'],r['method'],r['cohort'])]
        counts = Counter(x['status'] for x in group)
        assert len(group)==len({x['instance_id'] for x in group})==int(r['identified_cases']), r
        assert counts['resolved']==int(r['official_resolved']), r
        assert counts['unresolved']==int(r['official_unresolved']), r

    for prop in ['root_step_cases','ablation_case_outcomes','ablation_pairs','benchmark_case_outcomes',
                 'rank_retry_subset_cases','probe_recording_cases','historical_runtime_pairs',
                 'sensitivity_act_steps_test150','l2_r20_archived_results','training_banks','artifact_bindings',
                 'source_closure_audit','source_closure_cases','corrected_table1_evidence','corrected_tables2_to_6_evidence']:
        for r in read(prop):
            for key, path in r.items():
                if key.endswith(('_log','_logs')) or key in {'source_logs','archive_path','manifest','official_status'}:
                    assert not path or all(x in known_logs for x in path.split('|')), (key,path)

    for r in read('artifact_bindings'):
        path = OUT.parent/r['release_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256'],path

    memberships = REPO/'data/splits/skills_train_mini50_protocol_20260824'
    for suite,counts in [('lite',(150,150)),('verified',(350,50))]:
        tr,te = [set((memberships/f'swe_{suite}_{kind}{n}.txt').read_text().split())
                 for kind,n in zip(['train','test'],counts)]
        assert (len(tr),len(te))==counts and not tr&te, suite

    original = PAPER.read_bytes()
    parsed = tables(original.decode('utf-8'))
    verify_invariants(parsed)
    export = json.loads((PAPER.parent/'tables/tables.json').read_text())
    assert export['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert export['tables'] == parsed
    for number, table in parsed.items():
        with (PAPER.parent/'tables'/f'table_{number}.csv').open(newline='') as stream:
            assert list(csv.reader(stream)) == [table['columns'], *table['rows']]
    print(f'{len(known_logs)} original archived files matched SHA-256. '
          f'{len(read("benchmark_summary"))} benchmark rows, all original ablation cells, '
          f'and {len(parsed)} corrected paper exports verified.')


if __name__=='__main__':
    verify()
