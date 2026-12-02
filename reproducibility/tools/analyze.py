"""Rebuild paired MICA tables and case-level inclusion from archived records."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import re
import statistics

from collect import ABLATION, COMPARISONS, GPT_OLD, GPT_PAIRED, RETRY


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if HERE.name=='tools' and HERE.parent.name=='reproducibility' else HERE/'github_ready'
LOGS = Path(os.environ.get('MICA_FINAL_LOGS', REPO.parent/'final_logs')).resolve()
ROOT = LOGS / '138'
OUT = REPO / 'reproducibility' / 'results'
BINARY = {'resolved', 'unresolved'}
BACKENDS = {'agentracer': 'agenttracer_v2', 'llmjudge': 'llm_as_judge'}
CONDITIONS = ['mi_skills', 'mi_only', 'skills_only', 'llm_only', 'threshold020', 'threshold040']
PROBES = {'get_attention_to_goal':'direct_attention_hook',
          'get_hidden_state_norm':'direct_hidden_state_hook',
          'get_logits_entropy':'served_model_topk_logprobs'}

# Apply to the frozen monitor diagnosis, before attaching any rerun outcome.
# Multiple marker families are exposed separately and grouped as mixed.
MARKERS = {
    'tool_invocation_or_edit_application': (
        r'non[ -]existent tool|tool.{0,35}(?:invalid|reject|not exist)|'
        r'(?:invalid|wrong) (?:parameter|argument|command)|validation error|'
        r'patch (?:was |is )?not applied|replacement (?:never|did not)|'
        r'edit (?:was rejected|never happened)|(?:literal|exact) string|ambiguous replacement|'
        r'failed to apply|(?:edit|change) (?:did not|never) (?:apply|happen)'
    ),
    'wrong_target_or_context': (
        r'(?:wrong|incorrect|non[ -]existent) (?:file|path|module|class|function|method|location|target)|'
        r'(?:unrelated|irrelevant) (?:file|function|change|code|to the (?:issue|reported))|'
        r'wrong (?:spot|place)|misplaced|wrong (?:repository|directory)|instead of (?:editing|modifying)'
    ),
    'invalid_code_or_dependency': (
        r'(?:syntax|indentation|name|import|attribute)error|undefined (?:variable|name)|'
        r'invalid (?:python |code )?syntax|(?:wrong|incorrect|invalid) indentation|'
        r'(?:without|missing|never) import(?:ing|s)?|malformed (?:code|edit|patch)'
    ),
    'verification_or_premature_finish': (
        r'(?:without|never|not) (?:properly |adequately )?(?:verif|validat|test|reproduc)|'
        r'(?:did not|didn.t|failed to) (?:run (?:the )?test|verify|validate|reproduce)|'
        r'premature|claimed success|false (?:positive|success)|insufficient testing'
    ),
    'incomplete_or_incorrect_semantics': (
        r'incomplete|incorrect (?:logic|behavior|behaviour|result|condition|implementation)|'
        r'original (?:bug|issue) (?:remains|persist|unchanged)|does not (?:address|handle|fix|resolve)|'
        r'failed to (?:address|handle|fix|resolve)|did not (?:address|handle|fix|resolve)|'
        r'unhandled|edge case|contract|unconditionally'
    ),
}
FALLBACK = re.compile(r'attribution failed|no valid step|empty (?:response|diagnosis)|no error (?:found|detected)', re.I)


def load(path):
    return json.loads(path.read_text())


def lines(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source(path):
    return str(path.relative_to(LOGS)) if path and path.is_file() else ''


def csv_rows(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def diagnosis_class(reason):
    if not reason or FALLBACK.search(reason):
        return 'unattributed', ''
    hits = [label for label, pattern in MARKERS.items() if re.search(pattern, reason, re.I)]
    return (hits[0] if len(hits) == 1 else 'mixed' if hits else 'unclassified'), '|'.join(hits)


def valid_step(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def root_step():
    result = []
    legacy = ROOT / GPT_OLD / 'formal_l1/generation/results.jsonl'
    sources = [(legacy, 'old_L1', 'agentracer', 'GPTOSS-20B', 'gptoss20b'),
               (legacy, 'old_L1', 'llmjudge', 'GPTOSS-20B', 'gptoss20b')]
    for backend, directory in [('agentracer', 'l1_agentracer'), ('llmjudge', 'l1_llmjudge_merged')]:
        sources.append((ROOT / GPT_PAIRED / directory / 'generation/results.jsonl',
                        'frozen_L1', backend, 'GPTOSS-20B', 'gptoss20b'))
    four_b = ROOT / Path(COMPARISONS).parent / 'yingboyun_qwen35_4b_new_mica_20260916'
    for backend, directory in [('agentracer', 'new_l1_agentracer'), ('llmjudge', 'new_l1_llmjudge')]:
        method = four_b / directory / 'merged/generation/results.jsonl'
        if method.is_file():
            sources.append((method, 'frozen_L1', backend, 'Qwen3.5-4B', 'qwen35_4b'))
    nine_b = ROOT / Path(COMPARISONS).parent / 'yingboyun_qwen35_9b_l1_pure_locator_v3_20260923'
    for backend, directory in [('agentracer', 'new_l1_agentracer'), ('llmjudge', 'new_l1_llmjudge')]:
        method = nine_b / directory / 'generation/results.jsonl'
        if method.is_file():
            sources.append((method, 'frozen_L1', backend, 'Qwen3.5-9B', 'qwen35_9b'))
    for method_path, protocol, backend, model, model_key in sources:
        diag_path = ROOT / COMPARISONS / model_key / 'frozen/diagnoses' / f'{BACKENDS[backend]}.jsonl'
        monitor_from_round1 = not diag_path.is_file()
        if monitor_from_round1:
            diag_path = ROOT / COMPARISONS / model_key / 'arms' / BACKENDS[backend] / 'generation/results.jsonl'
        monitor = {item['task_id']: item for item in lines(diag_path)}
        generation = {item['task_id']: item for item in lines(method_path)}
        for case in sorted(generation.keys() | monitor.keys()):
            row = generation.get(case, {})
            mon = monitor.get(case, {})
            candidate = (row.get('candidate_analyses') or [{}])[0]
            frozen = row.get('localization_result') or {}
            mi_id = candidate.get('step_id') if protocol == 'old_L1' else row.get('error_step_id')
            mon_id = mon.get('error_step_id')
            mi_idx = candidate.get('step_index') if protocol == 'old_L1' else frozen.get('error_step')
            mon_idx = mon.get('error_step_index')
            reason = mon.get('locate_reason') or ''
            if monitor_from_round1:
                first = next((r for r in mon.get('rounds',[]) if r.get('round_num')==1),{})
                feedback = first.get('ca_feedback') or ''
                heading = re.search(r'^Rewind target: step (\d+)\s*$',feedback,re.M)
                mon_idx = int(heading.group(1)) if heading else None
                mon_id = first.get('error_step_id')
                reason = feedback
            exclusion = ''
            if not row or not mon:
                exclusion = 'missing_row'
            elif not row.get('trajectory_id') or row['trajectory_id'] != mon.get('trajectory_id'):
                exclusion = 'different_trajectory'
            elif row.get('ground_truth_assisted') or mon.get('ground_truth_assisted') or mon.get('reference_patch_supplied'):
                exclusion = 'reference_assisted'
            elif FALLBACK.search(reason):
                exclusion = 'monitor_fallback'
            elif not all((mi_id, mon_id, valid_step(mi_idx), valid_step(mon_idx))):
                exclusion = 'missing_step'
            elif (mi_id == mon_id) != (mi_idx == mon_idx):
                exclusion = 'uuid_index_conflict'
            elif protocol == 'old_L1' and (row.get('error_step_id') != mi_id or not candidate.get('probe_results')):
                exclusion = 'unverified_mi_top1'
            elif protocol == 'frozen_L1' and not row.get('localization_reused'):
                exclusion = 'unverified_frozen_localization'
            result.append(dict(model=model, dataset='Lite test150', protocol=protocol,
                backend=backend, instance_id=case, trajectory_id=row.get('trajectory_id'),
                monitor_round=1,
                monitor_step_id=mon_id, monitor_step_index=mon_idx, method_step_id=mi_id,
                method_step_index=mi_idx, included=not exclusion,
                changed=(mi_id != mon_id) if not exclusion else None, exclusion=exclusion,
                method_log=source(method_path), monitor_log=source(diag_path)))
    csv_rows('root_step_cases', result)
    groups = defaultdict(list)
    for row in result:
        groups[row['model'], row['protocol'], row['backend']].append(row)
    summary = []
    for (model, protocol, backend), rows in groups.items():
        eligible = [r for r in rows if r['included']]
        changed = sum(r['changed'] for r in eligible)
        summary.append(dict(model=model, protocol=protocol, backend=backend, expected=len(rows), paired=len(eligible),
                            changed=changed, change_pct=round(100 * changed / len(eligible), 4) if eligible else None,
                            excluded=dict(Counter(r['exclusion'] for r in rows if not r['included']))))
    csv_rows('root_step_summary', summary)
    return summary


def official_index(paths):
    index = defaultdict(list)
    for path in sorted(paths):
        grade = load(path)
        case = grade.get('instance_id') or grade.get('task_id')
        if case and grade.get('status'):
            index[case].append((grade['status'], path))
    return index


def duration(row):
    secs = (row or {}).get('elapsed_total_s')
    if isinstance(secs, (float, int)) and math.isfinite(secs) and secs > 0:
        return secs
    return None


def ablation():
    root = ROOT / ABLATION
    plan = load(root / 'plan.json')
    grade_by_cell = {d.name: official_index(d.glob('lane*/official_eval/*/status.json'))
                     for d in (root / 'official').iterdir() if d.is_dir()}
    data, locators = {}, {}
    for job in plan['jobs']:
        cell, case = job['cell'], job['case']
        task = root / 'results' / cell / case
        terminal_path = task / 'terminal.json'
        generation_path = task / 'generation/results.jsonl'
        gen = lines(generation_path)
        term = load(terminal_path) if terminal_path.is_file() else {}
        grade = grade_by_cell.get(cell, {}).get(case, [])
        status_set = {value for value, _ in grade}
        row = gen[0] if len(gen) == 1 and gen[0].get('task_id') == case else {}
        if len(status_set) > 1:
            state = 'conflicting_official_status'
        elif status_set:
            state = next(iter(status_set))
        elif not term:
            state = 'missing_terminal'
        else:
            state = 'no_official_valid_patch' if term.get('valid_generated') else (term.get('failure_reason') or 'not_evaluable')
        record = dict(job, instance_id=case, official_or_generation_state=state,
                      official_status_log='|'.join(source(p) for _, p in grade),
                      generation_log=source(generation_path), terminal_log=source(terminal_path),
                      localization_digest=row.get('localization_immutable_digest'),
                      trajectory_id=row.get('trajectory_id'), attempt_rounds=len(row.get('rounds', [])),
                      elapsed_total_s=duration(row), valid_generated=term.get('valid_generated'),
                      runtime_validated=term.get('runtime_validated'), runner_error=bool(row.get('error')),
                      delivery=term.get('SDK_delivery_recorded'),
                      end_to_end_ok=state in BINARY)
        data[cell, case] = record
        if job['arm'] == 'locator_only':
            locators[job['backend'], case] = (row.get('localization_result') or {}, record)
    csv_rows('ablation_case_outcomes', list(data.values()))
    methods = []
    for cell in sorted({cell for cell, _ in data}):
        results = [row for (name, _), row in data.items() if name == cell]
        counts = Counter(r['official_or_generation_state'] for r in results)
        methods.append(dict(cell=cell, target=len(results), resolved=counts['resolved'],
                            unresolved=counts['unresolved'], other=len(results)-counts['resolved']-counts['unresolved'],
                            recovery_pct=round(100*counts['resolved']/len(results), 4),
                            composed_test150_resolved=plan['baseline_resolved']+counts['resolved'], outcome_counts=dict(counts)))
    csv_rows('ablation_summary', methods)
    pairs = []
    for (backend, case), (loc, control) in sorted(locators.items()):
        label, hits = diagnosis_class(loc.get('error_reason', ''))
        for arm in CONDITIONS:
            treatment = data[f'{backend}_{arm}', case]
            same = all([control['localization_digest'], control['trajectory_id'],
                        control['localization_digest'] == treatment['localization_digest'],
                        control['trajectory_id'] == treatment['trajectory_id']])
            cb, tb = control['official_or_generation_state'], treatment['official_or_generation_state']
            if not same:
                exclusion = 'missing_or_different_frozen_binding'
            elif cb not in BINARY or tb not in BINARY:
                exclusion = 'nonbinary_outcome'
            else:
                exclusion = ''
            clock_ok = (not exclusion and all(r['elapsed_total_s'] and r['attempt_rounds'] > 0 and
                                               r['runtime_validated'] and not r['runner_error']
                                               for r in (control, treatment)))
            pairs.append(dict(backend=backend, arm=arm, instance_id=case, original_error_type=loc.get('error_type'),
                              category=label, category_markers=hits, paired=not exclusion, exclusion=exclusion,
                              control_status=cb, mica_status=tb, clock_eligible=clock_ok,
                              clock_exclusion='' if clock_ok else exclusion or 'no_valid_elapsed_or_rounds',
                              control_s=control['elapsed_total_s'], mica_s=treatment['elapsed_total_s'],
                              control_rounds=control['attempt_rounds'], mica_rounds=treatment['attempt_rounds'],
                              control_gen_log=control['generation_log'], mica_gen_log=treatment['generation_log'],
                              control_eval_log=control['official_status_log'], mica_eval_log=treatment['official_status_log']))
    csv_rows('ablation_pairs', pairs)
    groups = defaultdict(list)
    for row in pairs:
        groups[row['backend'], row['arm'], row['category']].append(row)
    gains = []
    for (backend, arm, label), rows in groups.items():
        valid = [r for r in rows if r['paired']]
        before = sum(r['control_status'] == 'resolved' for r in valid)
        after = sum(r['mica_status'] == 'resolved' for r in valid)
        gains.append(dict(backend=backend, arm=arm, error_type=label, target=len(rows), pairs=len(valid),
                          control_resolved=before, mica_resolved=after,
                          recovered=sum(r['control_status']=='unresolved' and r['mica_status']=='resolved' for r in valid),
                          regressed=sum(r['control_status']=='resolved' and r['mica_status']=='unresolved' for r in valid),
                          delta_pp=round(100*(after-before)/len(valid),4) if valid else None))
    csv_rows('error_type_gain', sorted(gains,key=lambda r:(r['backend'],r['arm'],r['error_type'])))
    exposure = []
    exposure_pairs = []
    for r in pairs:
        if r['arm'] not in {'mi_skills', 'mi_only'}:
            continue
        pp = root/'results'/f"{r['backend']}_{r['arm']}"/r['instance_id']/'measurement_audit.jsonl'
        source_rows = lines(pp)
        probe_values = source_rows[0].get('probe_results',{}) if source_rows else {}
        for probe, transport in PROBES.items():
            reading = probe_values.get(probe,{})
            exposure_pairs.append(dict(r, probe=probe, recorded_on_first_audit=(reading.get('_source')==transport),
                                       measurement_log=source(pp)))
    csv_rows('probe_recording_cases', exposure_pairs)
    buckets = defaultdict(list)
    for r in exposure_pairs:
        if r['recorded_on_first_audit']:
            buckets[r['backend'],r['arm'],r['category'],r['probe']].append(r)
    for (backend,arm,category,probe), records in sorted(buckets.items()):
        valid = [r for r in records if r['paired']]
        a = sum(r['control_status']=='resolved' for r in valid)
        b = sum(r['mica_status']=='resolved' for r in valid)
        exposure.append(dict(backend=backend,arm=arm,error_type=category,probe=probe,
                             recorded=len(records),paired=len(valid),control_resolved=a,method_resolved=b,
                             delta_pp=round(100*(b-a)/len(valid),4) if valid else None))
    csv_rows('probe_recording_strata', exposure)
    timing = []
    for backend in BACKENDS:
        for arm in CONDITIONS:
            pool = [r for r in pairs if r['backend']==backend and r['arm']==arm]
            for same_round_only in (False, True):
                sample = [r for r in pool if r['clock_eligible'] and (not same_round_only or
                          r['control_rounds']==r['mica_rounds'])]
                if not sample:
                    continue
                a = [r['control_s'] for r in sample]
                b = [r['mica_s'] for r in sample]
                timing.append(dict(backend=backend, arm=arm, same_round_only=same_round_only, pairs=len(sample),
                    target=len(pool), control_mean_s=round(statistics.mean(a),4), mica_mean_s=round(statistics.mean(b),4),
                    mean_delta_s=round(statistics.mean(y-x for x,y in zip(a,b)),4),
                    median_delta_s=round(statistics.median(y-x for x,y in zip(a,b)),4),
                    increase_pct=round(100*(sum(b)/sum(a)-1),4),
                    median_case_pct=round(statistics.median(100*(y/x-1) for x,y in zip(a,b)),4)))
    csv_rows('runtime_overhead', timing)
    return methods, gains, timing


def historical_elapsed():
    rows = []
    for backend, pure, arm, l1_status in (
        ('agentracer', 'agenttracer_v2', 'l1_agentracer', 'l1_agentracer'),
        ('llmjudge', 'llm_as_judge', 'l1_llmjudge_merged', 'l1_llmjudge'),
    ):
        p = ROOT/COMPARISONS/'gptoss20b/arms'/pure/'generation/results.jsonl'
        m = ROOT/GPT_PAIRED/arm/'generation/results.jsonl'
        pg = official_index((ROOT/COMPARISONS/'gptoss20b/official_eval/evaluation/models').glob(
            f'gptoss20b-{pure.replace("_","-")}-test106/status/*.json' if backend=='llmjudge' else
            'gptoss20b-agenttracer-v2-test106/status/*.json'))
        mg = official_index((ROOT/GPT_PAIRED/l1_status).glob('official_eval/evaluation/models/*/status/*.json'))
        pure_by_case = {r['task_id']:r for r in lines(p)}
        mica_by_case = {r['task_id']:r for r in lines(m)}
        for case in sorted(pure_by_case.keys() & mica_by_case.keys()):
            a,b = pure_by_case[case], mica_by_case[case]
            ga,gb = pg.get(case,[]),mg.get(case,[])
            prec = lambda row: ((row.get('serving_provenance') or {}).get('before') or {}).get('precision')
            assert len(ga)<=1 and len(gb)<=1
            same = a.get('trajectory_id')==b.get('trajectory_id') and a.get('error_step_id')==b.get('error_step_id')
            no_error = all(r.get('rounds') and not r.get('error') and duration(r) for r in (a,b))
            inc = bool(same and no_error and ga and gb and ga[0][0] in BINARY and gb[0][0] in BINARY)
            rows.append(dict(backend=backend, instance_id=case,included=inc,
                             exclusion='' if inc else 'different_trajectory_or_step' if not same else
                             'nonbinary_or_no_valid_elapsed',
                             monitor_precision=prec(a), mica_precision=prec(b),
                             monitor_s=duration(a), mica_s=duration(b),
                             monitor_log=source(p), mica_log=source(m),
                             monitor_status_log=source(ga[0][1]) if ga else '', mica_status_log=source(gb[0][1]) if gb else ''))
    csv_rows('historical_runtime_pairs',rows)
    data = []
    for backend in BACKENDS:
        group = [r for r in rows if r['included'] and r['backend']==backend]
        if group:
            a = [r['monitor_s'] for r in group]
            b = [r['mica_s'] for r in group]
            data.append(dict(backend=backend, pairs=len(group), monitor_mean_s=statistics.mean(a),
                             mica_mean_s=statistics.mean(b), increase_pct=100*(sum(b)/sum(a)-1),
                             median_delta_s=statistics.median(y-x for x,y in zip(a,b)),
                             precision_pairs=dict(Counter(f"{r['monitor_precision']}->{r['mica_precision']}" for r in group))))
    csv_rows('historical_runtime_summary', data)


def manifest():
    rows = []
    for path in sorted(LOGS.rglob('*')):
        if path.is_file() and path.name != 'SHA256SUMS.csv':
            with path.open('rb') as stream:
                rows.append(dict(path=source(path), bytes=path.stat().st_size,
                                 sha256=hashlib.file_digest(stream,'sha256').hexdigest()))
    with (LOGS/'SHA256SUMS.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path','bytes','sha256'])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    roots = root_step()
    methods, gains, timing = ablation()
    historical_elapsed()
    print(json.dumps({'root_step': roots, 'ablation': methods, 'runtime': timing}, indent=2))
    manifest()
