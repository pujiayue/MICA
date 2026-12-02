"""Build the publication case dataset from archived evidence, or verify it portably."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re


REPRO = Path(__file__).resolve().parents[1]
BUNDLE = REPRO.parent / 'data' / 'official_experiments'
SPLIT = REPRO.parent / 'data/splits/skills_train_mini50_protocol_20260824'
DATASETS = {'lite': 150, 'verified': 50}
BINARY = {'resolved', 'unresolved'}
OCT = '138/mica_empty_output_retry_20261014/merged_results/MERGED_RESULTS.json'
NOV = '138/gptoss_l1_feedback_20261125'
AB = '138/gptoss_l1_ablation_v2_20261010'
FRESH = '138/gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps'
SENS = '138/gptoss_sensitivity_current_official_20261008'
SENS_OLD = '138/gptoss_lite_sensitivity_138_20260928'
ARMS = ['locator_only', 'mi_only', 'skills_only', 'mi_skills', 'llm_only', 'threshold020', 'threshold040']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


def split_ids(dataset):
    return set((SPLIT / f'swe_{dataset}_test{DATASETS[dataset]}.txt').read_text().split())


class Archive:
    def __init__(self, root):
        self.root = root
        self.oct = self.load(OCT)
        self.bench = defaultdict(dict)
        self.terminal = defaultdict(dict)
        for row in read_csv(REPRO / 'results/benchmark_case_outcomes.csv'):
            if row['in_scope'] == 'True':
                identity = row['model'], row['dataset'], row['method']
                state = 'missing_record' if row['status'] == 'missing_status' else row['status']
                self.bench[identity][row['instance_id']] = (state, row['source_logs'].split('|'))
        for row in read_csv(REPRO / 'results/source_closure_cases.csv'):
            identity = row['model'], row['dataset'], row['method'], row['run']
            state = row['recorded_outcome']
            assert state in {'runner_pass', 'runner_fail', 'regrade_pass', 'regrade_fail'} or state in BINARY
            normalized = 'resolved' if state.endswith('_pass') else 'unresolved' if state.endswith('_fail') else state
            self.terminal[identity][row['instance_id']] = (normalized, [row['source_log']])
        self.gpt = self.base('gpt-oss-20B', 'lite')
        self.failed = {case for case, (status, _) in self.gpt.items() if status == 'unresolved'}
        assert len(self.failed) == 106

    def record(self, path):
        return str(path.relative_to(self.root))

    def load(self, name):
        return load(self.root / name)

    def base(self, model, dataset):
        alias = 'GPTOSS-20B' if model == 'gpt-oss-20B' else model
        out = self.bench[alias, dataset, 'Baseline test']
        assert set(out) == split_ids(dataset)
        return out

    def statuses(self, *patterns, allow_conflicts=False):
        rows = defaultdict(list)
        for pattern in patterns:
            for p in sorted(self.root.glob(pattern)):
                row = load(p)
                rows[row['instance_id']].append((row['status'], self.record(p)))
        outcomes = {}
        for case, evidence in rows.items():
            kinds = {status for status, _ in evidence}
            assert allow_conflicts or len(kinds) == 1, (case, evidence)
            outcome = kinds.pop() if len(kinds) == 1 else 'conflicting_status'
            outcomes[case] = (outcome, [path for _, path in evidence])
        return outcomes

    def sensitivity(self, cell):
        rel = f'{SENS}/{cell}/retained_official.json'
        old = self.load(rel)
        aggregate = (old.get('aggregate_complete') or {}).get('source', {})
        direct = self.statuses(
            f'{SENS}/{cell}/lane*/official_eval/*/status.json',
            f'{SENS_OLD}/{cell}/evaluation/models/*/status/*.json',
        )
        if 'official_case_status' in aggregate:
            direct = {case: (status, [rel]) for case, status in aggregate['official_case_status'].items()}
            repair = Path(aggregate['repair_root']).relative_to('/new_disk1/jiayue_pu_data')
            for evidence in (self.root / '138' / repair).glob('*summary.json'):
                if load(evidence).get('official_case_status') == aggregate['official_case_status']:
                    for _, refs in direct.values():
                        refs.append(self.record(evidence))
        elif 'raw_invalid_patch_ids' in aggregate:
            for case in aggregate['raw_invalid_patch_ids']:
                status, paths = direct[case]
                assert status in {'eval_error', 'unresolved'}
                direct[case] = ('unresolved', paths + [rel])
        for case, row in old['cases'].items():
            assert case not in direct
            name = str(Path(row['source']).relative_to('/new_disk1/jiayue_pu_data'))
            direct[case] = (row['status'], [rel])
            if (self.root / '138' / name).is_file():
                direct[case][1].append('138/' + name)
        summary = self.load(f'{SENS}/status.json')['cells'][cell]
        assert len(direct) == summary['official_terminal'], cell
        assert sum(state == 'resolved' for state, _ in direct.values()) == summary['resolved'], cell
        return direct

    def count_manifest(self, raw_stages, resolved, manifest):
        data = {}
        for stage in raw_stages:
            data.update(stage)
        accepted = set(resolved)
        for case, (state, paths) in list(data.items()):
            if state == 'resolved' and case not in accepted:
                data[case] = ('resolved_outside_selected_merge', [manifest, *paths])
        for case in resolved:
            state, paths = data.get(case, ('missing_record', []))
            data[case] = ('resolved', [manifest, *paths] if state in {'resolved', 'conflicting_status'} else [manifest])
        return data

    def ablation(self, cell, full=False):
        orig = self.statuses(f'{AB}/official/{cell}/lane*/official_eval/*/status.json')
        follow = self.statuses(
            f'138/mica_empty_output_retry_20261014/official/ablation_v2__{cell}/lane*/official_eval/*/status.json')
        if full and cell == 'agentracer_mi_skills':
            extra = self.statuses(f'138/gptoss_l1_full_retry_then_test150_steps_20261011/official/{cell}/lane*/official_eval/*/status.json')
            repair = self.statuses(f'138/mica_empty_output_retry_20261014/official/full_L1_extra__{cell}/lane*/official_eval/*/status.json')
            passed = self.oct['full_L1_supplement']['agentracer']['after_ids']
            return self.count_manifest([orig, extra, follow, repair], passed, OCT)
        if full and cell == 'llmjudge_mi_skills':
            plan = f'{NOV}/rank_retry_plan_20261126.json'
            end = f'{NOV}/rank_retry_status.json'
            previous = self.load(plan)['rank_retry_previous_resolved']['mi_skills']
            state = self.load(end)
            new = state['by_arm']['mi_skills']['resolved']
            passed = set(previous) | set(new)
            assert len(passed) == state['cumulative_by_arm']['mi_skills'] == 26
            new_outcomes = {job.split('/', 1)[1]: (status, [end])
                            for job, status in state['official_by_job'].items()
                            if job.split('/', 1)[0] == 'feedback_rank_retry_20261126_mi_skills'}
            historic = {case: ('resolved', [plan]) for case in previous}
            extra = self.statuses(f'138/gptoss_l1_full_retry_then_test150_steps_20261011/official/{cell}/lane*/official_eval/*/status.json')
            data = self.count_manifest([orig, extra, follow, new_outcomes, historic], passed, end)
            assert set(case for case, (status, _) in data.items() if status == 'resolved') == passed
            return data
        passed = self.oct['ablation'][cell]['cumulative_resolved_ids']
        return self.count_manifest([orig, follow], passed, OCT)

    def fresh(self, cell):
        initial = self.statuses(f'{FRESH}/official/{cell}/lane*/official_eval/*/status.json', allow_conflicts=True)
        retry = self.statuses(f'138/mica_empty_output_retry_20261014/official/{cell}/lane*/official_eval/*/status.json',
                              allow_conflicts=True)
        merged = self.oct['fresh_test150'][cell]
        counts = merged.get('conditional_pipeline_ids', merged.get('cumulative_resolved_ids'))
        assert isinstance(counts, list)
        evidence = self.count_manifest([initial, retry], counts, OCT)
        inherited = set(merged.get('new_baseline_successes_not_L1_recovery', []))
        if inherited:
            base = self.fresh(f"baseline_steps{cell.split('steps', 1)[1]}")
            for case in inherited:
                assert case in counts and base[case][0] == 'resolved'
                evidence[case][1].extend(base[case][1])
        return evidence

    def primary_runs(self):
        for row in read_csv(REPRO / 'results/corrected_table1_evidence.csv'):
            if not row['target']:
                continue
            model, method = row['backbone'], row['column']
            dataset = 'lite' if row['benchmark'].startswith('Lite') else 'verified'
            alias = 'GPTOSS-20B' if model == 'gpt-oss-20B' else model
            base = self.base(model, dataset)
            run = row['audit_method']
            carry = method not in {'Base', 'L3 (1)', 'L3 (2)'}
            if model == 'gpt-oss-20B' and dataset == 'lite' and method in {'AT', 'Judge', 'L1-AT', 'L1-J'}:
                localizer = 'agentracer' if method in {'AT', 'L1-AT'} else 'llmjudge'
                cell = f'{localizer}_mi_skills' if method.startswith('L1-') else f'{localizer}_locator_only'
                direct = self.ablation(cell, full=method.startswith('L1-'))
                run = cell
            else:
                direct = self.terminal.get((model, dataset, method, run)) or self.bench[alias, dataset, run]
            if row['evidence_status'] == 'historical_denominator_mismatch':
                exclusion = 'sympy__sympy-13895'
                assert exclusion not in direct and base[exclusion][0] == 'unresolved'
                path = next(p for p in row['source_logs'].split('|') if p.endswith('/frozen/manifest.json'))
                direct = {**direct, exclusion: ('excluded_no_trajectory', [path])}
            if run == 'AdaMAST (Oct 9 + Oct 14 retry)':
                direct = dict(direct)
                pattern = '138/mica_empty_output_retry_20261014/results/adamast_qwen9b/*/terminal.json'
                for path in sorted(self.root.glob(pattern)):
                    if not load(path)['valid_generated']:
                        case = path.parent.name
                        assert direct[case][0] == 'missing_record'
                        direct[case] = ('not_evaluable', [self.record(path)])
            yield (1, row['row'], method, model, dataset, run, carry, row['paper_resolved'],
                   row['evidence_status'], direct, base, int(row['observed_resolved']))

    def supplementary_runs(self):
        for row in read_csv(REPRO / 'results/corrected_tables2_to_6_evidence.csv'):
            table, i, arm = int(row['table']), int(row['row']), row['arm']
            settings = row['setting']
            if table == 4:
                cell = f"{arm}{'_L1' if arm != 'baseline' else ''}_steps{settings}"
                direct, carry = self.fresh(cell), False
                base = direct if arm == 'baseline' else self.fresh(f'baseline_steps{settings}')
            else:
                base, carry = self.gpt, True
                if row['scope'] == 'reused_full_cumulative':
                    cell = f'{arm}_mi_skills'
                    direct = self.ablation(cell, full=True)
                elif table == 6:
                    cell = f'{arm}_{ARMS[i-1]}'
                    direct = self.ablation(cell)
                else:
                    cell = f'{arm}_steps{settings}' if table == 2 else f'{arm}_k{re.search(r"[157]", settings).group()}'
                    direct = self.sensitivity(cell)
            yield (table, str(i), arm, 'gpt-oss-20B', 'lite', cell, carry, row['paper'].split('/')[0],
                   row['evidence_status'], direct, base, int(row['reconciled_archive_count']))


def public_result(item):
    table, row, method, model, dataset, run, carry, paper, audit, direct, base, expected = item
    run_id = f't{table}-{row.zfill(2)}-{re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")}'
    cohort = split_ids(dataset)
    assert set(direct) <= cohort, run_id
    cases = []
    for case in sorted(cohort):
        baseline, base_refs = base.get(case, ('missing_record', []))
        attempted, refs = direct.get(case, ('missing_record', []))
        assert not carry or baseline in BINARY, (run_id, case)
        if carry and baseline == 'resolved':
            assert attempted == 'missing_record', (run_id, case)
            status, basis, refs = 'resolved', 'inherited_frozen_baseline', base_refs
        else:
            status = attempted
            basis = 'selected_run' if attempted != 'missing_record' else 'no_binary_evidence'
        cases.append(dict(run_id=run_id, instance_id=case, baseline_status=baseline,
                          run_status=attempted, final_status=status, basis=basis,
                          source_logs='|'.join(sorted(set(refs) - {''}))))
    count_field = 'run_status' if table != 1 and carry else 'final_status'
    assert sum(c[count_field] == 'resolved' for c in cases) == expected, (run_id, run, expected)
    assert all(c['source_logs'] for c in cases if c['final_status'] in BINARY)
    return dict(run_id=run_id, table=table, row=int(row), method=method, model=model, dataset=dataset,
                run=run, carry_baseline=carry, paper_reference_resolved=int(paper), audit_status=audit), cases


def summary(result, cases):
    states = Counter(c['final_status'] for c in cases)
    return {
        **result,
        'test_total': len(cases),
        'test_resolved': states['resolved'],
        'test_unresolved': states['unresolved'],
        'test_without_binary_result': len(cases) - states['resolved'] - states['unresolved'],
        'test_rate_pct': round(100 * states['resolved'] / len(cases), 2),
        'recovery_target': sum(c['baseline_status'] == 'unresolved' for c in cases) if result['carry_baseline'] else 0,
        'recovered': sum(c['baseline_status'] == 'unresolved' and c['run_status'] == 'resolved' for c in cases)
        if result['carry_baseline'] else 0,
        'run_evaluation_records': sum(c['run_status'] in BINARY | {'eval_error', 'invalid_patch'} for c in cases),
    }


def markdown(results, paper):
    text = [
        '# Formal results generated from case records', '',
        'Source of truth: [cases.csv](cases.csv). Every result cell links to its run ID. '
        'Counts use the frozen test cohort, including cases with no binary outcome. '
        'The supplied paper reference is preserved separately.', '',
    ]
    for n in range(1, 7):
        paper_table = paper['tables'][str(n)]
        text += [f"## Table {n}. {paper_table['title']}", '',
                 '| Run ID | Model | Dataset | Setting | Method | Evaluation records | Recovered / recovery target | Test resolved | Test rate | Without binary result |',
                 '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for r in results:
            if r['table'] != n:
                continue
            setting = (paper_table['rows'][r['row'] - 1][0] if n != 1 else r['run'])
            recovered = f"{r['recovered']}/{r['recovery_target']}" if r['carry_baseline'] else '—'
            text.append(f"| `{r['run_id']}` | {r['model']} | {r['dataset']} | {setting} | {r['method']} | "
                        f"{r['run_evaluation_records']} | {recovered} | {r['test_resolved']}/{r['test_total']} | {r['test_rate_pct']:.2f}% | "
                        f"{r['test_without_binary_result']} |")
        text.append('')
    return '\n'.join(text)


def build(archive, paper):
    by_ref = {r['path']: r for r in read_csv(archive.root / 'SHA256SUMS.csv')}
    out, cases = [], []
    for item in [*archive.primary_runs(), *archive.supplementary_runs()]:
        run, group = public_result(item)
        out.append(run)
        cases.extend(group)
    for row in cases:
        refs = set(row['source_logs'].split('|')) - {''}
        for path in list(refs):
            if path.startswith('138/yingboyun_archive/20261011/root/'):
                peer = path.replace('138/yingboyun_archive/20261011/root/', 'yingboyun/root/', 1)
                if peer in by_ref and by_ref[peer]['sha256'] == by_ref[path]['sha256']:
                    refs.add(peer)
        row['source_logs'] = '|'.join(sorted(refs))
    used = {p for row in cases for p in row['source_logs'].split('|') if p}
    BUNDLE.mkdir(parents=True, exist_ok=True)
    write_csv(BUNDLE / 'cases.csv', cases)
    write_csv(BUNDLE / 'sources.csv', [by_ref[p] for p in sorted(used)])
    (BUNDLE / 'runs.json').write_text(json_text(out), encoding='utf-8')
    results = recompute(out, cases, used)
    write_csv(BUNDLE / 'tables.csv', results)
    (BUNDLE / 'TABLES.md').write_text(markdown(results, paper), encoding='utf-8')


def recompute(runs, cases, sources):
    grouped = defaultdict(list)
    for row in cases:
        grouped[row['run_id']].append(row)
        assert all(p in sources for p in row['source_logs'].split('|') if p)
    assert len(grouped) == len(runs) == len({r['run_id'] for r in runs})
    results = []
    for run in runs:
        rows = grouped[run['run_id']]
        assert len(rows) == len({c['instance_id'] for c in rows}) == DATASETS[run['dataset']]
        assert {c['instance_id'] for c in rows} == split_ids(run['dataset'])
        assert all(c['source_logs'] for c in rows if c['final_status'] in BINARY)
        for case in rows:
            inherited = case['basis'] == 'inherited_frozen_baseline'
            assert inherited == (run['carry_baseline'] and case['baseline_status'] == 'resolved')
            assert case['final_status'] == ('resolved' if inherited else case['run_status'])
        results.append(summary(run, rows))
    return results


def verify(paper):
    runs = load(BUNDLE / 'runs.json')
    cases = read_csv(BUNDLE / 'cases.csv')
    sources = {r['path'] for r in read_csv(BUNDLE / 'sources.csv')}
    out = recompute(runs, cases, sources)
    assert read_csv(BUNDLE / 'tables.csv') == [{k: str(v) for k, v in row.items()} for row in out]
    assert (BUNDLE / 'TABLES.md').read_text() == markdown(out, paper)
    print(f'Verified {len(cases)} case rows, {len(out)} table result cells, and {len(sources)} archive references.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Build from the private original-log archive')
    args = parser.parse_args()
    paper = load(REPRO / 'paper/tables/tables.json')
    if args.archive:
        build(Archive(args.archive), paper)
    verify(paper)


if __name__ == '__main__':
    main()
