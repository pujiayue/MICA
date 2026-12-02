"""Materialize release ledgers without pooling trials or resolving verdict conflicts."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from analyze import REPO, LOGS, OUT, ROOT, BINARY, csv_rows, load, lines, source
from collect import ARCHIVE, ARCHIVED_DATA1, COMPARISONS, GPT_OLD, GPT_PAIRED, Q36_COMPLETION, RETRY


MODELS = dict(gptoss='GPTOSS-20B', qwen36='Qwen3.6-35B-A3B',
              qwen4b='Qwen3.5-4B', qwen9b='Qwen3.5-9B')
KEYS = dict(gptoss='gptoss20b', qwen36='qwen36_35b_a3b', qwen4b='qwen35_4b', qwen9b='qwen35_9b')
SLUGS = dict(gptoss='gptoss20b', qwen36='qwen36-35b-a3b', qwen4b='qwen35-4b', qwen9b='qwen35-9b')
SPLITS = REPO / 'data' / 'splits' / 'skills_train_mini50_protocol_20260824'
CASESETS = {name: set((SPLITS / f'swe_{name}_test{size}.txt').read_text().split())
            for name, size in [('lite', 150), ('verified', 50)]}
TARGET = {'lite': 150, 'verified': 50}
BAD_ATTEMPTS = {'invalid_initial_attempts', 'quarantine', 'scratch'}
LITE_BASELINE = LOGS / 'local_snapshot' / 'historical_baseline_lite_test150.json'
NINE_VERIFIED = 'mica_new_verified_mini_matrix_20260917/qwen35_9b'
NINE_FALLBACK = f'{NINE_VERIFIED}/l1_llmjudge_blind_pure_fallback_v1_20260920'
NINE_ADAMAST = 'adamast_lite_qwen35_9b_20261007'
CASE_ROWS = []
SUMMARY = []
UNREADABLE = []


def row_iterator(patterns):
    paths = sorted({p.resolve() for pattern in patterns for p in ROOT.glob(pattern)})
    for path in paths:
        if any(part in BAD_ATTEMPTS or 'invalid_delivery' in part for part in path.parts):
            continue
        try:
            if path.suffix == '.jsonl':
                rows = lines(path)
            else:
                parsed = load(path)
                rows = parsed if isinstance(parsed,list) else [parsed]
        except (UnicodeError,json.JSONDecodeError) as error:
            UNREADABLE.append(dict(log=source(path), error=str(error)))
            continue
        for row in rows:
            if not isinstance(row,dict):
                continue
            case = row.get('instance_id') or row.get('task_id')
            status = row.get('status')
            if case and isinstance(status,str):
                yield case, status, path


def add(model, dataset, method, cohort, entries, targets=None, base=None, expected=None):
    grouped = defaultdict(list)
    for case, state, path in entries:
        grouped[case].append((state, source(path)))
    targets = set(targets) if targets is not None else set(grouped)
    outcomes = {}
    for case in sorted(targets | grouped.keys()):
        evidence = grouped.get(case, [])
        labels = {state for state, _ in evidence}
        state = next(iter(labels)) if len(labels)==1 else 'conflicting_status' if labels else 'missing_status'
        included = case in targets
        if included:
            outcomes[case] = state
        CASE_ROWS.append(dict(dataset=dataset, model=MODELS[model], method=method, cohort=cohort,
                              instance_id=case, in_scope=included, status=state,
                              baseline_status=(base or {}).get(case,''),
                              source_logs='|'.join(sorted({path for _,path in evidence})),
                              raw_statuses='|'.join(sorted(labels)),
                              exclusion='' if included and state in BINARY else
                              'outside_declared_cohort' if not included else state))
    count = Counter(outcomes.values())
    size = expected if expected is not None else len(targets)
    resolved = count['resolved']
    row = dict(dataset=dataset, model=MODELS[model], method=method, cohort=cohort,
               target=size, identified_cases=len(targets), official_resolved=resolved,
               official_unresolved=count['unresolved'], other_or_missing=size-resolved-count['unresolved'],
               official_binary_rate_pct=round(100*resolved/size,4) if size else None)
    if base is not None:
        recovery = sum(outcomes.get(case)=='resolved' for case, state in base.items() if state=='unresolved')
        regression = sum(outcomes.get(case)=='unresolved' for case, state in base.items() if state=='resolved')
        base_count = sum(state=='resolved' for state in base.values())
        total = base_count+recovery if cohort=='baseline_failure_subset' else resolved
        row.update(baseline_resolved=base_count, recoveries=recovery, regressions=regression,
                   test_resolved_or_known_lower_bound=total,
                   test_pct=round(100*total/TARGET[dataset],4), net_vs_baseline=total-base_count)
    SUMMARY.append(row)
    return outcomes


def path_outcomes(path, items):
    return [(case, state, path) for case,state in items.items()]


def nine_b_lite_branches(base, failed):
    doc = ROOT / NINE_ADAMAST / 'official_summary.json'
    ledger = load(doc)
    initial = list(row_iterator([f'{NINE_ADAMAST}/eval*/official_eval/*/status.json']))
    assert len(initial) == len({i for i, _, _ in initial}) == 72
    assert {i: s for i, s, _ in initial} == ledger['official_case_status']
    assert failed == set(load(ROOT / NINE_ADAMAST / 'test_unresolved.json'))
    retry = list(row_iterator(['mica_empty_output_retry_20261014/official/adamast_qwen9b/lane*/official_eval/*/status.json']))
    assert len(retry) == 3 and all(s == 'unresolved' for _, s, _ in retry)
    assert not {i for i, _, _ in initial} & {i for i, _, _ in retry}
    add('qwen9b','lite','AdaMAST (Oct 9 + Oct 14 retry)','baseline_failure_subset',
        initial + retry,failed,base)

    probe_roots = [
        (f'{ARCHIVE}/yingboyun_qwen35_9b_new_l1_20260919/new_l1_official_eval/evaluation/models/*agentracer*',
         'pre-v3 full90'),
        (f'{ARCHIVED_DATA1}/qwen35_9b_l1_v5_retention_official_eval_20260924/agentracer/evaluation/models/*',
         'v5 pure-success subset'),
    ]
    for pattern, label in probe_roots:
        batch = list(row_iterator([f'{pattern}/status/*.json']))
        assert batch and {i for i, _, _ in batch} <= failed
        targets = {i for i, _, _ in batch}
        add('qwen9b','lite',f'L1-AgentTracer ({label})',
            'baseline_failure_subset' if targets == failed else 'pure_success_retention_subset',
            batch,targets,base if targets == failed else None)


def nine_b_verified_same_patch(base, failed):
    missing = 'sphinx-doc__sphinx-9229'
    alias = 'sphinx-doc--sphinx-9229'
    root = ROOT / NINE_FALLBACK
    selected = {r['task_id']: r for r in load(root/'selection_manifest.json')['cases']}
    assert set(selected) == failed and not load(root/'selection_manifest.json')['test_labels_used_for_selection']
    original = list(row_iterator([f'{NINE_FALLBACK}/official_eval/*/status.json']))
    assert {i for i, _, _ in original} == failed - {missing}
    errors = lines(root/f'official_eval/{alias}/harness/status.jsonl')
    assert errors == [{'instance_id': missing, 'status': 'eval_error'}]
    prior = ROOT/'mica_methods_full150_20260905/qwen35_9b/llm_judge/swe_verified/recovery_eval'
    reports = [load(d/f'{alias}/harness/summary.json') for d in (root/'official_eval', prior)]
    assert all(d['dataset'] == 'princeton-nlp/SWE-bench_Verified' for d in reports)
    inputs = [lines(d/f'_inputs/{alias}.jsonl') for d in (root/'official_eval', prior)]
    assert all(len(r) == 1 and r[0]['instance_id'] == missing for r in inputs)
    assert inputs[0][0]['model_patch'] == inputs[1][0]['model_patch']
    assert sha256(inputs[0][0]['model_patch'].encode()).hexdigest() == selected[missing]['selected_patch_sha256']
    prior_status = prior/f'{alias}/status.json'
    older = load(prior_status)
    assert older['instance_id'] == missing and older['status'] == 'unresolved'
    assert reports[0]['eval_error'] == 1 and reports[1]['unresolved'] == 1
    add('qwen9b','verified','L1-LLMJudge (direct harness)',
        'baseline_failure_subset',original + [(missing,'eval_error',root/f'official_eval/{alias}/harness/status.jsonl')],
        failed,base)
    add('qwen9b','verified','L1-LLMJudge (same-patch audit)',
        'baseline_failure_subset',original + [(missing,'unresolved',prior_status)],failed,base)


def baseline():
    baselines = {}
    base_sources = {
        ('gptoss', 'lite'): [f'{ARCHIVE}/yingboyun_lite_official_eval/evaluation/models/gptoss20b-act-baseline-final/status/*.json'],
        ('qwen4b', 'lite'): [f'{ARCHIVE}/yingboyun_lite_official_eval/evaluation/models/qwen35-4b-act-baseline-final/status/*.json'],
        ('qwen9b', 'lite'): ['qwen35_9b_swe_lite_full300/current/*/*/status.json', 'qwen35_9b_swe_lite_full300/current/*/status/*.json',
                             'mica_frozen_act_qwen35_20260909/*/swe_lite/initial_eval/*/status.json'],
        ('qwen36', 'lite'): ['qwen36_act_only_strict_repair_20260814/swe_lite/eval/*/status.json',
                             'qwen36_full_baseline_queue_20260728/eval/lite_official/*/status.json',
                             'disk4/jiayue_pu/MICA/openhands_swebench_lite/runs/*/*/status.json'],
        ('gptoss', 'verified'): ['gptoss20b_swe_verified_full500_20260901/eval/verified_official/*/status.json'],
        ('qwen4b', 'verified'): ['qwen35_4b_swe_verified_full500_20260907/eval/verified_official/*/status.json',
                                  'qwen35_4b_swe_verified_tail4_20260920/eval/*/status.json'],
        ('qwen36', 'verified'): ['qwen36_act_only_strict_repair_20260814/swe_verified/eval/*/status.json',
                                 'qwen36_full_baseline_queue_20260728/eval/verified_official/*/status.json',
                                 'disk4/jiayue_pu/MICA/openhands_swebench_verified/runs/*/*/status.json'],
        ('qwen9b', 'verified'): ['qwen35_9b_full_baseline_20260801/eval/verified_official/*/status.json',
                                 'qwen35_9b_full_baseline_20260801/eval/verified_tail5_20260917/*/status.json'],
    }
    historical_lite = LITE_BASELINE
    verified = ROOT/'mica_auto_l3_optimizer_20260927/rounds/r0016/r0016_campaign/verified_comparison.json'
    for model in MODELS:
        for dataset in TARGET:
            entries = list(row_iterator(base_sources.get((model,dataset), [])))
            if model=='qwen9b' and dataset=='lite':
                full = list(row_iterator(['../local_snapshot/qwen35_9b_swe_lite_full300/current/final_baseline/status/*.json']))
                if full:
                    entries = full
            members = REPO/'reproducibility'/'datasets'/f'{dataset}_instances.jsonl'
            expected = {row['instance_id'] for row in lines(members)}
            add(model,dataset,'Baseline full inventory','full_dataset',entries,expected)
            if dataset=='lite':
                if model in {'gptoss','qwen4b'}:
                    main = [e for e in entries if e[0] in CASESETS[dataset]]
                else:
                    old = load(historical_lite)['models'][model]['cases']
                    main = [(key,val['status'],historical_lite) for key,val in old.items()]
            else:
                main = path_outcomes(verified,load(verified)['models'][model]['baseline']['outcomes'])
            baselines[model,dataset] = add(model,dataset,'Baseline test','frozen_test',main,CASESETS[dataset])
    return baselines


def methods(baselines):
    def legacy_path(name):
        return f'{ARCHIVE}/{name}'

    verified_l3 = ROOT / 'mica_auto_l3_optimizer_20260927/rounds/r0016/r0016_campaign/verified_comparison.json'
    selected = load(verified_l3)['models']
    lite_l3 = LITE_BASELINE
    l3_retry = ROOT/'mica_l3_own_regression_retry_20261007/progress.json'
    l3_retry_summary = load(l3_retry)['groups']

    for model, model_key in KEYS.items():
        for dataset in TARGET:
            base = baselines[model,dataset]
            failed = {case for case,state in base.items() if state=='unresolved'}
            slug = SLUGS[model]
            if dataset == 'lite':
                manifest = ROOT/COMPARISONS/model_key/'frozen/manifest.json'
                if manifest.is_file() and load(manifest).get('test_input_exclusions'):
                    eligible = {x['task_id'] for x in load(manifest)['evidence'] if x['split']=='test'}
                    assert eligible <= failed and len(eligible)==load(manifest)['test_unresolved']
                    ignored = failed-eligible
                    for i in sorted(ignored):
                        CASE_ROWS.append(dict(dataset=dataset,model=MODELS[model],method='frozen monitor/L1 scope',
                                              cohort='baseline_failure_subset',instance_id=i,in_scope=False,
                                              status='excluded',baseline_status=base[i],source_logs=source(manifest),
                                              exclusion='no_baseline_action_trajectory'))
                    failed = eligible
                monitor_root = f'{COMPARISONS}/{model_key}/official_eval/evaluation/models'
                controls = {
                    'AgentTracer': [f'{monitor_root}/{slug}-agenttracer-v2-*/status/*.json'],
                    'LLM-as-Judge': [f'{monitor_root}/{slug}-llm-as-judge-*/status/*.json'],
                    'AdaMAST': [f'{monitor_root}/{slug}-adamast-*/status/*.json',
                               f'{legacy_path("yingboyun_adamast_lite_20260923")}/{model_key}/official_eval/models/*/status/*.json'],
                }
                l1_root = {
                    'gptoss': f'{GPT_PAIRED}/*/official_eval/evaluation/models/*',
                    'qwen4b': f'{legacy_path("yingboyun_qwen35_4b_new_mica_20260916")}/new_l1_official_eval/evaluation/models/*',
                    'qwen9b': f'{legacy_path("yingboyun_qwen35_9b_l1_pure_locator_v3_20260923")}/official_eval/evaluation/models/*',
                }.get(model)
                if l1_root:
                    controls.update({'L1-AgentTracer': [f'{l1_root}agentracer*/status/*.json'],
                                     'L1-LLMJudge': [f'{l1_root}llmjudge*/status/*.json']})
                else:
                    q36_l1 = legacy_path('qwen36_lite_new_l1_cpu_official_eval_20260923')
                    root_q36_pure = 'mica_methods_mini50_20260824/qwen36_35b_a3b'
                    controls['AgentTracer'] = [f'{root_q36_pure}/agenttracer/swe_lite/recovery_eval/*/status.json']
                    controls['LLM-as-Judge'] = [f'{root_q36_pure}/llm_judge/swe_lite/recovery_eval/*/status.json']
                    controls.update({f'L1-{name} (archived eval)':
                                     [f'{q36_l1}/evaluation/{arm}/models/*/status/*.json']
                                     for name,arm in [('AgentTracer','agentracer'),('LLMJudge','llm_judge')]})
                    q36_final = ROOT / Q36_COMPLETION / 'official_eval'
                    if (q36_final / 'summary.json').is_file():
                        closure = load(q36_final / 'summary.json')
                        frozen = load(ROOT / Q36_COMPLETION / '../frozen_source/unresolved.json')
                        assert closure['all_binary'] and closure['instances_per_model'] == len(failed) == 64
                        assert set(frozen) == failed
                        for name, arm in [('AgentTracer', 'agentracer'), ('LLMJudge', 'llmjudge')]:
                            run = f'qwen36-35b-a3b-new-l1-{arm}-test64-completed'
                            pattern = f'{Q36_COMPLETION}/official_eval/models/{run}/status/*.json'
                            cases = list(row_iterator([pattern]))
                            assert len(cases) == len({case for case, _, _ in cases}) == len(failed)
                            assert {case for case, _, _ in cases} == failed
                            assert sum(x[1] == 'resolved' for x in cases) == closure['models'][run]['resolved']
                            controls[f'L1-{name}'] = [pattern]
                if model=='gptoss':
                    controls['old_L1']=[f'{GPT_OLD}/formal_l1/official_eval/evaluation/models/*/status/*.json']
                if model=='qwen9b':
                    nine_b_lite_branches(base, failed)
                shared = list(row_iterator([f'mica_l3_r0016_lite_four_20261002/lite_v3_r0016_{model}/eval*/official_eval/*/status.json']))
                l3_base = {i:v['status'] for i,v in load(lite_l3)['models'][model]['cases'].items()}
            else:
                controls = {'AdaMAST': [f'adamast_verified_mini50_20260923/{model_key}/*/official_eval/*/status.json']}
                if model == 'qwen36':
                    roots = 'mica_methods_mini50_20260824/qwen36_35b_a3b'
                    controls.update({name: [f'{roots}/{arm}/swe_verified/recovery_eval/*/status.json']
                                     for name, arm in [('AgentTracer', 'agenttracer'), ('LLM-as-Judge', 'llm_judge')]})
                if model == 'gptoss':
                    controls.update({name:[f'mica_methods_mini50_strict_20260910/gptoss20b/{arm}/swe_verified/recovery_eval/*/status.json']
                                     for name,arm in [('AgentTracer','agentracer'),('LLM-as-Judge','llm_judge')]})
                if model in {'qwen4b','qwen9b'}:
                    pure = {'qwen4b':'qwen35_4b_verified_mini50_pure_20260920',
                            'qwen9b':'qwen35_9b_verified_mini50_pure_closure_20260917'}[model]
                    controls.update({name:[f'{pure}/jobs/{arm}/*/attempt-*/official_eval/*/status.json']
                                     for name,arm in [('AgentTracer','agentracer'),('LLM-as-Judge','llm_judge')]})
                if model == 'qwen4b':
                    qc = ROOT/'mica_new_verified_mini_matrix_20260920/qwen35_4b/l1_final_selection_revalidation_v3_pytest_reporting/audit.json'
                    audit = load(qc)
                    for arm,name in [('agentracer','L1-AgentTracer'),('llm_judge','L1-LLMJudge')]:
                        evaluated = f'mica_new_verified_mini_matrix_20260920/qwen35_4b/l1_jobs/{arm}/*/attempt-*/official_eval/*/status.json'
                        initial = list(row_iterator([evaluated]))
                        raw = add(model,dataset,f'{name} (initial grading)', 'baseline_failure_subset',initial,failed,base)
                        resolved = set(audit['before'][arm]['l1_official_resolved'])
                        changes = {x['task_id']: x for x in audit['revalidated'] if x['method']==arm}
                        merged = [(i,'resolved',qc) for i in resolved]
                        for i,info in changes.items():
                            pp = ROOT / Path(info['status_path']).relative_to('/new_disk1/jiayue_pu_data')
                            assert load(pp)['status']==info['status']=='resolved'
                            merged.append((i,'resolved',pp))
                        merged.extend(e for e in initial if e[0] not in resolved|changes.keys())
                        add(model,dataset,f'{name} (protected final selection)', 'baseline_failure_subset',merged,failed,base)
                if model == 'qwen9b':
                    controls.update({'L1-LLMJudge (blind fallback)': ['mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/official_eval/*/status.json']})
                    nine_b_verified_same_patch(base, failed)
                    for name, arm in [('AgentTracer','agentracer'),('LLM-as-Judge','llm_judge')]:
                        originals = list(row_iterator([
                            f'mica_methods_mini50_strict_20260909/qwen35_9b/{arm}/swe_verified/recovery_eval/*/status.json'
                        ]))
                        closure = list(row_iterator(controls[name]))
                        assert not {i for i, _, _ in originals} & {i for i, _, _ in closure}
                        assert {i for i, _, _ in originals + closure} == failed
                        add(model,dataset,f'{name} (closed)', 'baseline_failure_subset', originals + closure, failed, base)
                shared = path_outcomes(verified_l3, selected[model]['l3']['outcomes'])
                l3_base = base
            for name,patterns in controls.items():
                add(model,dataset,name,'baseline_failure_subset',row_iterator(patterns),failed,base)
            if dataset=='lite' and model in {'gptoss','qwen4b'}:
                extra_full = {
                    'gptoss':{f'old_L{i}':[f'{GPT_OLD}/formal_online/official_eval/evaluation/models/*-l{i}-*/status/*.json'] for i in (2,3)},
                    'qwen4b':{f'L2 {name} (earlier variant)':[f'{legacy_path("yingboyun_qwen35_4b_new_mica_20260916")}/new_l2_official_eval/evaluation/models/*-l2-{fragment}-*/status/*.json']
                              for name, fragment in [('AgentTracer','agentracer'),('LLMJudge','llmjudge')]},
                }[model]
                for name,patterns in extra_full.items():
                    add(model,dataset,name,'all_test_single_run',row_iterator(patterns),CASESETS[dataset],base)
            add(model,dataset,'L3 generalized r0016','all_test_single_run',shared,CASESETS[dataset],l3_base)
            if (model, dataset) == ('qwen4b', 'lite'):
                merge = ROOT/'mica_l3_4b_merged_until_above_baseline_20261004/merged_result.json'
                if merge.is_file():
                    report = load(merge)
                    outcomes = report['case_status']
                    assert outcomes.keys() == CASESETS[dataset]
                    assert sum(v=='resolved' for v in outcomes.values()) == report['resolved'] == 75
                    assert all(report['case_evidence'][key]['status'] == value for key, value in outcomes.items())
                    add(model,dataset,'L3 generalized r0016 + targeted retries',
                        'all_test_cumulative_extra_budget',path_outcomes(merge,outcomes),CASESETS[dataset],l3_base)
            prefix = f'{dataset}_{model}'
            initial = list(row_iterator([f'mica_l3_own_dataset_r0016_20261004/runs/{prefix}/*/eval*/official_eval/*/status.json']))
            initial_state = add(model,dataset,'L3 self-experience r0016','all_test_single_run',initial,CASESETS[dataset],l3_base)
            supplemental = l3_retry_summary[prefix]
            retry_paths = [f'mica_l3_own_regression_retry_20261007/runs/{prefix}/wave*/*/eval*/official_eval/*/status.json']
            retry_index = defaultdict(list)
            for case, state, path in row_iterator(retry_paths):
                retry_index[case].append((state,path))
            recovered = set(supplemental['retry_recovered'])
            if not all(any(state=='resolved' for state,_ in retry_index[i]) and l3_base.get(i)=='resolved' for i in recovered):
                continue
            cumulative = list(e for e in initial if e[0] not in recovered)
            for i in sorted(recovered):
                cumulative.extend((i,state,path) for state,path in retry_index[i] if state=='resolved')
            final = add(model,dataset,'L3 self-experience r0016 + targeted retries',
                        'all_test_cumulative_extra_budget',cumulative,CASESETS[dataset],l3_base)
            assert sum(v=='resolved' for v in final.values()) == supplemental['cumulative_resolved'], (prefix, initial_state)


def supplemental_tables():
    pool = ROOT/RETRY
    state = load(pool/'rank_retry_status.json')
    plan = load(pool/'rank_retry_plan_20261126.json')
    data = []
    totals = []
    for arm, previous in plan['rank_retry_previous_resolved'].items():
        cell = f'feedback_rank_retry_20261126_{arm}'
        grades = list(row_iterator([f'{RETRY}/official/{cell}/lane*/official_eval/*/status.json']))
        found = {case for case, outcome, _ in grades if outcome=='resolved'}
        audited_map = {key.split('/',1)[1]:val for key,val in state['official_by_job'].items() if key.startswith(cell+'/')}
        assert found == {i for i,s in audited_map.items() if s=='resolved'}
        files = {case:source(path) for case,_,path in grades}
        for case in sorted(audited_map):
            term = pool/'results'/cell/case/'terminal.json'
            data.append(dict(arm=arm, instance_id=case, state=audited_map[case],
                             counted_new_success=case in found and case not in previous,
                             official_status=files.get(case,''), terminal_log=source(term)))
        count = len(set(previous)|found)
        totals.append(dict(arm=arm, target=106, previous_resolved=len(previous), new_official_resolved=len(found-set(previous)),
                           cumulative_resolved=count, cumulative_pct=round(100*count/106,4),
                           controller_complete=state['complete'], target_status=source(pool/'rank_retry_status.json')))
    csv_rows('rank_retry_subset_cases',data)
    csv_rows('rank_retry_summary',totals)
    for fn, name in [('gptoss_sensitivity_current_official_20261008/status.json','sensitivity_top_k_archive'),
                     ('gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/status.json','sensitivity_act_steps_test150')]:
        path = ROOT/fn
        snapshot = load(path)
        csv_rows(name, [dict(cell=key,**val,source_log=source(path)) for key,val in snapshot['cells'].items()])
    l2 = []
    for setup, label in [('gpu45_r20_lite_20261031/MERGED_LITE_RESULTS.json','lite'),
                         ('r20_verified_validity_retry_20261101/MERGED_RESULTS.json','verified'),
                         ('qwen36_r20_transfer_20261103/MERGED_RESULTS.json','recorded_transfer')]:
        p = ROOT/'mica_l2_autoevolve_20261015'/setup
        d = load(p)
        if 'models' in d:
            l2.extend(dict(model=MODELS[k],dataset=label,**v,source_log=source(p)) for k,v in d['models'].items())
        else:
            l2.extend(dict(model=MODELS[d['model']],dataset=key,**v,source_log=source(p)) for key,v in d['datasets'].items())
    csv_rows('l2_r20_archived_results', l2)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    methods(baseline())
    csv_rows('benchmark_case_outcomes',CASE_ROWS)
    csv_rows('benchmark_summary',SUMMARY)
    supplemental_tables()
    csv_rows('unreadable_status_sources', list({x['log']:x for x in UNREADABLE}.values()))
