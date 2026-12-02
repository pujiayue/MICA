"""Export the supplied tables verbatim and build their independent evidence index."""
import argparse
import csv
from hashlib import sha256
import json
import re
from pathlib import Path

from analyze import LOGS, OUT, REPO, ROOT, csv_rows, load, source
from catalog import COMPARISONS, NINE_ADAMAST, NINE_FALLBACK


PAPER = REPO / 'reproducibility/paper/mica_experiment_tables_corrected.md'
OCTOBER = '138/mica_empty_output_retry_20261014/merged_results/MERGED_RESULTS.json'
NOVEMBER = '138/gptoss_l1_feedback_20261125/rank_retry_status.json'
SENSITIVITY = '138/gptoss_sensitivity_current_official_20261008/status.json'
MODELS = {'gpt-oss-20B': 'GPTOSS-20B', 'Qwen3.6-35B-A3B': 'Qwen3.6-35B-A3B',
          'Qwen3.5-4B': 'Qwen3.5-4B', 'Qwen3.5-9B': 'Qwen3.5-9B'}
METHODS = {
    'Base': ['Baseline test'], 'AT': ['AgentTracer', 'AgentTracer (full regrade)', 'AgentTracer (closed)'],
    'Judge': ['LLM-as-Judge', 'LLM-as-Judge (closed)'],
    'AdaMAST': ['AdaMAST', 'AdaMAST (Oct 9 + Oct 14 retry)'],
    'L1-AT': ['L1-AgentTracer', 'L1-AgentTracer (archived eval)',
              'L1-AgentTracer (protected final selection)', 'L1-AgentTracer (terminal selection)'],
    'L1-J': ['L1-LLMJudge', 'L1-LLMJudge (archived eval)', 'L1-LLMJudge (blind fallback)',
             'L1-LLMJudge (protected final selection)', 'L1-LLMJudge (terminal selection)',
             'L1-LLMJudge (direct harness)', 'L1-LLMJudge (same-patch audit)'],
    'L3 (1)': ['L3 self-experience r0016 + targeted retries', 'L3 self-experience r0016'],
    'L3 (2)': ['L3 generalized r0016', 'L3 generalized r0016 + targeted retries'],
}
LEGACY_NOTE = 'local_snapshot/9.30_meeting.md'


def read(name):
    with (OUT / f'{name}.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def tables(markdown):
    sections = re.split(r'^## Table (\d+)\. (.+)$', markdown, flags=re.M)
    result = {}
    for number, title, body in zip(sections[1::3], sections[2::3], sections[3::3]):
        matrix = [[cell.strip() for cell in line.strip().strip('|').split('|')]
                  for line in body.splitlines() if line.lstrip().startswith('|')]
        header, separator, *rows = matrix
        assert len(separator) == len(header) and all(re.fullmatch(r':?-+:?', x) for x in separator)
        assert all(len(row) == len(header) for row in rows), number
        result[number] = {'title': title, 'columns': header, 'rows': rows}
    assert {num: len(t['rows']) for num, t in result.items()} == {
        '1': 12, '2': 6, '3': 8, '4': 3, '5': 4, '6': 7}
    return result


def main_evidence(table):
    selected = read('benchmark_summary')
    originals = read('benchmark_case_outcomes')
    secondary_file = OUT / 'source_closure_audit.csv'
    secondary = read('source_closure_audit') if secondary_file.is_file() else []
    evidence = []
    for idx, row in enumerate(table['rows'], 1):
        model, benchmark, *scores = row
        if model:
            current = model
        for key, score in zip(METHODS, scores):
            record = dict(table=1, row=idx, backbone=current, benchmark=benchmark,
                          column=key, paper_pct=score, paper_resolved='', target='',
                          evidence_status='paper_blank', evaluated='', observed_resolved='',
                          audit_method='', source_logs='')
            evidence.append(record)
            if score in {'', '—'}:
                continue
            if benchmark == 'HybridGym':
                record.update(evidence_status='paper_reference_only')
                continue
            dataset, total = ('lite', 150) if benchmark == 'Lite (150)' else ('verified', 50)
            target_resolved = round(float(score) * total / 100)
            assert f'{100 * target_resolved / total:.2f}' == score
            record.update(paper_resolved=target_resolved, target=total)
            if current == 'gpt-oss-20B' and dataset == 'lite' and key in {'AT', 'Judge', 'L1-AT', 'L1-J'}:
                if key in {'AT', 'Judge'}:
                    rel = '138/gptoss_l1_ablation_v2_20261010/FINAL_RESULTS_20261011.json'
                    record.update(evidence_status='same_budget_ablation_control', evaluated=106,
                                  observed_resolved=target_resolved, source_logs=rel,
                                  audit_method='localization feedback only')
                else:
                    rel = OCTOBER if key == 'L1-AT' else NOVEMBER
                    recovered = (len(load(LOGS / rel)['full_L1_supplement']['agentracer']['after_ids'])
                                 if key == 'L1-AT' else load(LOGS / rel)['cumulative_by_arm']['mi_skills'])
                    assert 44 + recovered == target_resolved
                    record.update(evidence_status='cumulative_retry_reference', source_logs=rel,
                                  audit_method='multi-attempt schedule',
                                  observed_resolved=44 + recovered, evaluated=106)
                continue
            extra = [x for x in secondary if (x['model'], x['dataset'], x['method']) == (current, dataset, key)]
            matched_extra = [x for x in extra if x['combined_resolved'] == str(target_resolved)
                             and x['evidence_class'] != 'matching_official_closure_plus_original_summary']
            if matched_extra:
                row_audit = matched_extra[0]
                record.update(evidence_status=row_audit['evidence_class'],
                              evaluated=row_audit['case_records'], observed_resolved=target_resolved,
                              audit_method=row_audit['run'], source_logs=row_audit['source_logs'])
                continue
            candidates = [x for x in selected
                          if x['model'] == MODELS[current] and x['dataset'] == dataset
                          and x['method'] in METHODS[key]]
            if not candidates:
                if extra:
                    record.update(evidence_status='distinct_archived_run', audit_method=extra[0]['run'],
                                  evaluated=extra[0]['case_records'], observed_resolved=extra[0]['combined_resolved'],
                                  source_logs=extra[0]['source_logs'])
                else:
                    record.update(evidence_status='no_qualified_source')
                continue
            def combined(item):
                return int(item['test_resolved_or_known_lower_bound'] or item['official_resolved'])
            candidate = min(candidates, key=lambda x: (
                combined(x) != target_resolved, int(x['other_or_missing']), METHODS[key].index(x['method'])))
            observed = combined(candidate)
            missing = int(candidate['other_or_missing'])
            tab = int(candidate['official_resolved']) + int(candidate['official_unresolved'])
            paths = sorted({p for x in originals
                            if (x['model'], x['dataset'], x['method'], x['cohort']) ==
                            (candidate['model'], dataset, candidate['method'], candidate['cohort'])
                            and x['in_scope'] == 'True' for p in x['source_logs'].split('|') if p})
            status = ('matching_case_count' if not missing else 'matching_count_with_nonbinary')
            if observed != target_resolved:
                status = 'partial_evidence' if missing else 'distinct_archived_run'
            if current == 'Qwen3.5-4B' and dataset == 'lite' and key in {'AT', 'Judge', 'AdaMAST', 'L1-AT', 'L1-J'}:
                frozen_manifest = ROOT / COMPARISONS / 'qwen35_4b/frozen/manifest.json'
                scope = load(frozen_manifest)
                assert scope['test_unresolved_official'] == 76 and scope['test_unresolved_with_trajectory'] == 75
                assert [x['task_id'] for x in scope['test_input_exclusions']] == ['sympy__sympy-13895']
                assert int(candidate['baseline_resolved']) == 74 and tab == 75
                legacy_total = total - tab + int(candidate['official_resolved'])
                assert legacy_total == target_resolved and '75/150，50.00%' in (LOGS / LEGACY_NOTE).read_text()
                status = 'historical_denominator_mismatch'
                record.update(historical_composed_resolved=legacy_total)
                paths += [source(frozen_manifest), LEGACY_NOTE]
            if candidate['method'] == 'AdaMAST (Oct 9 + Oct 14 retry)':
                paths += [source(ROOT / NINE_ADAMAST / 'official_summary.json'),
                          '138/mica_empty_output_retry_20261014/EXPERIMENT_TERMINAL.json']
            if candidate['method'] == 'L1-LLMJudge (same-patch audit)':
                status = 'distinct_count_same_patch_audited'
                roots = [ROOT / NINE_FALLBACK / 'official_eval',
                         ROOT / 'mica_methods_full150_20260905/qwen35_9b/llm_judge/swe_verified/recovery_eval']
                for root in roots:
                    paths.extend(source(p) for p in root.glob('sphinx-doc--sphinx-9229/harness/*.json*'))
                    paths.append(source(root / '_inputs/sphinx-doc--sphinx-9229.jsonl'))
                paths.append(source(ROOT / NINE_FALLBACK / 'selection_manifest.json'))
            record.update(evidence_status=status, evaluated=tab, observed_resolved=observed,
                          audit_method=candidate['method'], source_logs='|'.join(paths))
    return evidence


def verify_invariants(parsed):
    tab = {i: content['rows'] for i, content in parsed.items()}
    outcomes = [tab['6'][3][1:3], tab['6'][3][3:5]]
    for index, (recover, combined) in enumerate(outcomes):
        assert [recover, combined] == tab['2'][4 + index][3:5]
        assert [recover, combined] == tab['3'][2 + index][3:5]
        assert recover == tab['5'][1][1 + index]
        assert combined.endswith(f"({tab['1'][0][6 + index]}%)")
        assert int(combined.split('/')[0]) == 44 + int(recover.split('/')[0])


def supplemental_evidence(parsed):
    result = []
    data = load(LOGS / OCTOBER)
    sensitivity = {r['cell']: r for r in read('sensitivity_top_k_archive')}
    keys = ['agentracer', 'llmjudge']
    methods = ['locator_only', 'mi_only', 'skills_only', 'mi_skills', 'llm_only', 'threshold020', 'threshold040']
    for tab in ('2', '3', '4', '5', '6'):
        for idx, row in enumerate(parsed[tab]['rows'], 1):
            if tab == '4':
                entries = [(key, v) for key, v in zip(['baseline', *keys], row[1:4])]
            elif tab == '6':
                entries = list(zip(keys, (row[1], row[3])))
            elif tab == '5':
                entries = list(zip(keys, row[1:3]))
            else:
                entries = [(keys[row[1] != 'AgentTracer'], row[3])]
            for key, paper in entries:
                original = None
                if tab == '4':
                    name = f"{key}{'_L1' if key != 'baseline' else ''}_steps{row[0]}"
                    cell = data['fresh_test150'][name]
                    original = len(cell['original_resolved_ids'])
                    observed = len(cell['cumulative_resolved_ids' if key == 'baseline' else 'conditional_pipeline_ids'])
                    rel, protocol = OCTOBER, 'fresh_test150_conditional_cumulative'
                elif (tab == '2' and row[0] == '500') or (tab == '3' and row[0].startswith('3')) or (
                        tab == '5' and '3 (' in row[0]) or (tab == '6' and idx == 4):
                    if key == 'agentracer':
                        cell = data['full_L1_supplement'][key]
                        observed, original, rel = len(cell['after_ids']), len(cell['before_ids']), OCTOBER
                    else:
                        cell = load(LOGS / NOVEMBER)
                        observed, rel = cell['cumulative_by_arm']['mi_skills'], NOVEMBER
                    protocol = 'reused_full_cumulative'
                elif tab == '6':
                    name = f'{key}_{methods[idx-1]}'
                    cell = data['ablation'][name]
                    original, observed = len(cell['original_resolved_ids']), len(cell['cumulative_resolved_ids'])
                    rel, protocol = OCTOBER, 'ablation_with_retry_completion'
                else:
                    name = f'{key}_steps{row[0]}' if tab == '2' else f'{key}_k{re.search(r"[157]", row[0]).group()}'
                    cell = sensitivity[name]
                    observed = int(cell['resolved'])
                    original = observed
                    if tab in {'2', '3'}:
                        assert int(row[2].split('/')[0]) == int(cell['official_terminal'])
                    rel, protocol = SENSITIVITY, 'frozen_failures_official_sensitivity'
                paper_n = int(paper.split('/')[0])
                evidence = 'matching_archive_count' if paper_n==observed else 'distinct_archived_run'
                protocol_explanation = ''
                supporting = []
                if tab == '6' and idx == 6 and key == 'agentracer':
                    original_plan = ROOT / 'gptoss_l1_ablation_v2_20261010/plan.json'
                    full_plan = ROOT / 'gptoss_l1_full_retry_then_test150_steps_20261011/plan.json'
                    nominal = {job['threshold'] for job in load(original_plan)['jobs']
                               if job['cell'] == 'agentracer_threshold020'}
                    full = {job['threshold'] for job in load(full_plan)['jobs']}
                    assert nominal == {0.20} and full == {0.28}
                    assert original == 21 and observed == 23
                    assert len(data['full_L1_supplement']['agentracer']['after_ids']) == 31
                    raw_original = list(ROOT.glob(
                        'gptoss_l1_ablation_v2_20261010/official/agentracer_threshold020/lane*/official_eval/*/status.json'))
                    raw_retry = list(ROOT.glob(
                        'mica_empty_output_retry_20261014/official/ablation_v2__agentracer_threshold020/lane*/official_eval/*/status.json'))
                    for paths, field in [(raw_original, 'original_resolved_ids'), (raw_retry, 'retry_resolved_ids')]:
                        outcomes = [load(p) for p in paths]
                        assert {r['instance_id'] for r in outcomes if r['status'] == 'resolved'} == set(cell[field])
                    supporting = [source(p) for p in [original_plan, full_plan, *raw_original, *raw_retry]]
                    evidence = 'distinct_threshold_and_retry_budget'
                    protocol_explanation = '31 belongs to the 0.28 targeted-retry cell; 0.20 has 21 original plus 2 valid retry recoveries'
                result.append(dict(table=tab, row=idx, setting=row[0], arm=key, paper=paper,
                                   original_archive_count=original, reconciled_archive_count=observed,
                                   evidence_status=evidence, protocol_explanation=protocol_explanation,
                                   scope=protocol, source_log=rel, source_logs='|'.join(sorted(supporting))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corrected-table', type=Path)
    args = parser.parse_args()
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    if args.corrected_table:
        PAPER.write_bytes(args.corrected_table.read_bytes())
    payload = PAPER.read_bytes()
    parsed = tables(payload.decode('utf-8'))
    verify_invariants(parsed)
    bundle = PAPER.parent / 'tables'
    bundle.mkdir(exist_ok=True)
    for index, table in parsed.items():
        with (bundle / f'table_{index}.csv').open('w', newline='') as stream:
            csv.writer(stream).writerows([table['columns'], *table['rows']])
    (bundle / 'tables.json').write_text(json.dumps(
        {'source_sha256': sha256(payload).hexdigest(), 'tables': parsed}, ensure_ascii=False, indent=2) + '\n')
    audit = main_evidence(parsed['1'])
    supplement = supplemental_evidence(parsed)
    assert all((LOGS / p).is_file() for row in audit for p in row['source_logs'].split('|') if p)
    assert all((LOGS / row['source_log']).is_file() for row in supplement)
    csv_rows('corrected_table1_evidence', audit)
    csv_rows('corrected_tables2_to_6_evidence', supplement)
    print(f'Exported {len(parsed)} paper tables and {len(audit)} main-table evidence entries.')


if __name__ == '__main__':
    main()
