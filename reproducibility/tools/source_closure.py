"""Reconcile newly recovered completion records while preserving verdict provenance."""
from collections import Counter

from analyze import ROOT, csv_rows, lines, load, source
from catalog import CASESETS


MATRIX = ROOT / 'mica_new_verified_mini_matrix_20260917'
NINE = ROOT / 'qwen35_9b_verified_mini50_pure_closure_20260917'
GPT = ROOT / 'mica_new_verified_mini_matrix_20260915/gptoss20b/test'
OUTPUT = []
CASE_ROWS = []


def add(model, method, run, file, record_type, recovered, records, base):
    records = list(records)
    assert all(case in CASESETS['verified'] for case, _, _ in records)
    assert len({case for case, _, _ in records}) == len(records)
    paths = {source(file)}
    for case, state, path in records:
        paths.add(source(path))
        CASE_ROWS.append(dict(model=model, dataset='verified', method=method, run=run,
                              instance_id=case, recorded_outcome=state, evidence_class=record_type,
                              source_log=source(path)))
    OUTPUT.append(dict(model=model, dataset='verified', method=method, run=run,
                       recovery_count=recovered, combined_resolved=base + recovered,
                       case_records=len(records),
                       evidence_class=record_type, source_logs='|'.join(sorted(paths - {''}))))


def verified():
    for suffix in ['qwen36_35b_a3b', 'qwen36_35b_a3b_null_guidance_repair']:
        root = MATRIX / suffix
        summary = root / 'status.json'
        d = load(summary)
        assert d['state'] == 'complete'
        for localizer, key in [('agenttracer', 'L1-AT'), ('llm_judge', 'L1-J')]:
            records = []
            for directory in ['agenttracer', 'agentracer'] if localizer=='agenttracer' else [localizer]:
                for path in sorted(root.glob(f'jobs/{directory}/*/result.json')):
                    row = load(path)
                    assert isinstance(row['final_success'], bool)
                    records.append((row['task_id'], 'runner_pass' if row['final_success'] else 'runner_fail', path))
            count = Counter(status for _, status, _ in records)
            recovered = d['recovered'][localizer]
            assert count['runner_pass'] == recovered
            assert len(records) == d['completed_recovery_cases'][localizer] == 23
            add('Qwen3.6-35B-A3B', key, suffix, summary,
                'matching_terminal_selection' if suffix == 'qwen36_35b_a3b' else 'alternate_terminal_selection',
                recovered, records, base=27)

    summary = MATRIX / 'qwen35_9b/status.json'
    stats = load(summary)
    pure_stats = load(NINE / 'status.json')['methods']
    for arm, key, l1 in [('agentracer', 'AT', 'L1-AT'), ('llm_judge', 'Judge', 'L1-J')]:
        path = NINE / f'results/{arm}/results.jsonl'
        data = [(row['task_id'], row['official_status'], path) for row in lines(path)]
        cell = pure_stats[arm]
        assert len(data) == cell['closure_target']
        assert sum(state=='resolved' for _, state, _ in data) == cell['closure_resolved']
        assert cell['current_recovered'] == cell['original_recovered'] + cell['closure_resolved']
        add('Qwen3.5-9B', key, 'pure closure + original reported', NINE/'status.json',
            'matching_official_closure_plus_original_summary', cell['current_recovered'], data, base=16)
        cell = stats['l1'][arm]
        assert cell['completed']==cell['target']==34
        history = []
        for path in sorted((MATRIX / 'qwen35_9b' / 'l1_jobs' / arm).glob('*/complete.json')):
            row = load(path)
            outcome = row['result']
            assert outcome['validation_protocol'] == 'official_testspec_buildkit_v2'
            history.append((row['task_id'], 'runner_pass' if outcome['final_success'] else 'runner_fail', path))
        assert len(history) == cell['completed']
        assert sum(state=='runner_pass' for _, state, _ in history) == cell['recovered']
        add('Qwen3.5-9B', l1, 'matrix terminal', summary, 'runner_terminal',
            cell['recovered'], history, base=16)

    audit = ROOT/'mica_l1_agentracer_audit_20260916/pure_full33_regraded.json'
    grades = load(audit)
    records = [(x['task_id'], 'regrade_pass' if x['regraded_success'] else 'regrade_fail', audit)
               for x in grades['cases'] if x['audit_complete']]
    assert len(records) == grades['target_cases'] and grades['recovered_cases'] == 4
    assert sum(status=='regrade_pass' for _, status, _ in records) == grades['recovered_cases']
    add('gpt-oss-20B', 'AT', 'historical rounds regrade', audit,
        'matching_full_regrade', grades['recovered_cases'], records, base=17)

    for arm, key in [('agenttracer','L1-AT'), ('llm_judge','L1-J')]:
        p = GPT / arm / 'generation/results.jsonl'
        records = [(r['task_id'], 'runner_pass' if r['final_success'] else 'runner_fail', p) for r in lines(p)]
        assert len(records) == 33
        add('gpt-oss-20B', key, 'generated rounds with embedded testspec validator',
            p, 'runner_terminal', sum(status=='runner_pass' for _, status, _ in records),
            records, base=17)
    rerun = ROOT / 'mica_l1_agentracer_audit_20260916/rerun/agenttracer/generation/results.jsonl'
    records = [(r['task_id'], 'runner_pass' if r['final_success'] else 'runner_fail', rerun)
               for r in lines(rerun) if r['validation_protocol'] == 'official_testspec_buildkit_v2']
    end = GPT / 'agenttracer/validation_audit_status.json'
    audit = load(end)
    assert len(records) == audit['new_L1_completed'] == 33
    assert sum(status=='runner_pass' for _,status,_ in records) == audit['new_L1_recovered']
    add('gpt-oss-20B', 'L1-AT', '33-case validation reporting rerun', end,
        'matching_terminal_selection', audit['new_L1_recovered'], records, base=17)


if __name__ == '__main__':
    verified()
    csv_rows('source_closure_audit', OUTPUT)
    csv_rows('source_closure_cases', CASE_ROWS)
