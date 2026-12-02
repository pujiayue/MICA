"""Stream original evidence files from 138 without changing the source tree."""
from pathlib import Path
import sys
import tarfile
import json


ROOT = Path('/new_disk1/jiayue_pu_data')
ARCHIVE = 'yingboyun_archive/20261011/root/data/mica_experiments'
ARCHIVED_DATA1 = 'yingboyun_archive/20261011/root/data1/experiments'
Q36_COMPLETION = f'{ARCHIVED_DATA1}/qwen36_35b_a3b_new_l1_20260921/completion_20260930'
COMPARISONS = f'{ARCHIVE}/yingboyun_lite_comparison_methods'
GPT_PAIRED = f'{ARCHIVE}/yingboyun_gptoss20b_paired_feedback_20260915'
GPT_OLD = f'{ARCHIVE}/yingboyun_gptoss20b_formal_layers'
ABLATION = 'gptoss_l1_ablation_v2_20261010'
RETRY = 'gptoss_l1_feedback_20261125'

PATTERNS = {
    'official_case_release': [
        'gptoss_sensitivity_current_official_20261008/plan.json',
        'gptoss_sensitivity_current_official_20261008/*/retained_official.json',
        'gptoss_sensitivity_current_official_20261008/*/lane*/official_eval/*/status.json',
        'gptoss_lite_sensitivity_138_20260928/*/evaluation/models/*/status/*.json',
        'gptoss_lite_sensitivity_138_20260928/*/evaluation/summary.json',
    ],
    'official_case_sources': [
        'gptoss_sensitivity_fixed_remaining_20261008/official/*/lane*/official_eval/*/status.json',
        'gptoss_sensitivity_harmony_repair_20261008/official/*/lane*/official_eval/*/status.json',
        'gptoss_lite_sensitivity_138_20260928/official_repair_20261007/*/*summary.json',
        'gptoss_lite_sensitivity_138_20260928/official_repair_20261007/*/official_eval/*/status.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/STATUS_ALIAS_INTEGRITY_AUDIT_20261012_v1.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/PUBLIC_STATUS_COALESCE_CHECK_v1.json',
    ],
    'reconciliation_final_nine': [
        'gptoss_l1_ablation_20261009/EXPERIMENT_TERMINAL.json',
        'gptoss_l1_ablation_20261009/plan.json',
        'gptoss_l1_ablation_20261009/official/agentracer_threshold020/lane*/official_eval/*/status.json',
        'gptoss_l1_ablation_v2_20261010/results/agentracer_threshold020/*/config.yaml',
        'gptoss_l1_full_retry_then_test150_steps_20261011/results/agentracer_mi_skills/*/config.yaml',
        'gptoss_l1_full_retry_then_test150_steps_20261011/plan.json',
        'mica_empty_output_retry_20261014/plan.json',
        'mica_empty_output_retry_20261014/results/ablation__agentracer_threshold020/*/config.yaml',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/status.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/predictions.jsonl',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/official_eval/sphinx-doc--sphinx-9229/harness/*.json*',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/official_eval/sphinx-doc--sphinx-9229/harness/logs/**/run_instance.log',
        'adamast_lite_qwen35_9b_20261007/official_summary.json',
        'adamast_lite_qwen35_9b_20261007/COMPLETION_REPAIR_20261009.json',
        'adamast_lite_qwen35_9b_20261007/CPU_FOLLOWERS_CLOSED_20261009.json',
        'adamast_lite_qwen35_9b_20261007/test_unresolved.json',
        'adamast_lite_qwen35_9b_20261007/eval*/official_eval/*/status.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_best_of_v3_v4_v5_20260924/selection_manifest.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_best_of_v3_v4_v5_20260924/agentracer/oracle_best_case_ledger.jsonl',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_failed_only_v4_20260924/official_paired_status_20260924.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_new_l1_20260919/new_l1_official_eval/evaluation/summary.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923/official_eval/evaluation/summary.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v5_retention_official_eval_20260924/overview.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v5_retention_official_eval_20260924/*/evaluation/summary.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v5_retention_official_eval_20260924/*/evaluation/models/*/status/*.json',
        f'{COMPARISONS}/qwen35_4b/protocol_v2_manifest.json',
    ],
    'reconciliation_final_identity': [
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/official_eval/_inputs/sphinx-doc--sphinx-9229.jsonl',
        'mica_methods_full150_20260905/qwen35_9b/llm_judge/swe_verified/recovery_eval/_inputs/sphinx-doc--sphinx-9229.jsonl',
        'mica_methods_full150_20260905/qwen35_9b/llm_judge/swe_verified/recovery_eval/sphinx-doc--sphinx-9229/harness/*.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v3*/*/evaluation/summary.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_verbatim_v3_partial_eval_*/*/evaluation/summary.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_verbatim_v3_partial_eval_*/*/evaluation/models/*/status/*.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v4_*_eval_*/*/evaluation/summary.json',
        f'{ARCHIVED_DATA1}/qwen35_9b_l1_v4_*_eval_*/*/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_new_l1_20260919/new_l1_official_eval/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_feedback_v2_20260923/**/evaluation/summary.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_feedback_v2_20260923/**/evaluation/models/*/status/*.json',
    ],
    'reconciliation_l3_shared': [
        'mica_l3_4b_merged_until_above_baseline_20261004/merged_result.json',
        'mica_l3_4b_merged_until_above_baseline_20261004/README.md',
        'mica_l3_4b_rerun18_20261003/**/official_eval/*/status.json',
        'mica_l3_4b_remaining*_20261004/**/official_eval/*/status.json',
        'mica_l3_4b_merged_until_above_baseline_20261004/**/official_eval/*/status.json',
    ],
    'reconciliation_verified_terminal': [
        'mica_l1_agentracer_audit_20260916/validation_audit_status.json',
        'mica_l1_agentracer_audit_20260916/rerun/agenttracer/generation/results.jsonl',
        'mica_new_verified_mini_matrix_20260915/gptoss20b/test/agenttracer/validation_audit_status.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_jobs/*/*/complete.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_llmjudge_blind_pure_fallback_v1_20260920/*manifest*.json*',
    ],
    'reconciliation_merges': [
        'mica_empty_output_retry_20261014/merged_results/MERGED_RESULTS.*',
        'mica_empty_output_retry_20261014/EXPERIMENT_TERMINAL.json',
        'mica_empty_output_retry_20261014/official/*/lane*/official_eval/*/status.json',
        'mica_empty_output_retry_20261014/results/*/*/terminal.json',
    ],
    'reconciliation_pure': [
        'mica_methods_mini50_20260824/qwen36_35b_a3b/*/swe*/recovery_eval/*/status.json',
        'mica_methods_mini50_20260824/qwen36_35b_a3b/*/swe*/official/*.json*',
        'mica_methods_mini50_20260824/qwen36_35b_a3b/*/swe*/recovery/generation/summary.json',
        'mica_methods_mini50_strict_20260909/qwen35_9b/*/swe_verified/recovery_eval/*/status.json',
        'mica_methods_test150_20260909/qwen35_9b/*/swe_lite/recovery_eval/*/status.json',
        'mica_methods_test150_parallel_20260911/qwen35_9b/*/swe_lite/*/recovery_eval/*/status.json',
        'gptoss_l1_feedback_20261125/retry_status.json',
        'gptoss_l1_feedback_20261125/official/*/lane*/official_eval/*/status.json',
    ],
    'reconciliation_data1': [
        f'{Q36_COMPLETION}/selection_manifest.json',
        f'{Q36_COMPLETION}/official_eval/summary.json',
        f'{Q36_COMPLETION}/official_eval/**/status.json',
        f'{Q36_COMPLETION}/official_eval/**/status/*.json',
        f'{Q36_COMPLETION}/official_eval/**/status.jsonl',
        f'{Q36_COMPLETION}/official_eval/OFFICIAL_*',
        f'{Q36_COMPLETION}/*/generation/summary.json',
        f'{ARCHIVED_DATA1}/qwen36_35b_a3b_new_l1_20260921/frozen_source/*.json',
        f'{ARCHIVED_DATA1}/qwen36_35b_a3b_skills_training/**/frozen_manifest.json',
        f'{ARCHIVED_DATA1}/qwen36_35b_a3b_skills_training/**/skills/*/skill.json',
        f'{ARCHIVED_DATA1}/qwen36_35b_a3b_skills_training/**/skills/*/description.md',
        'qwen35_9b_verified_mini50_pure_closure_20260917/merged_localization/*.jsonl',
        'gptoss20b_verified_comparisons_gpu0_5_20260915/status.txt',
        'gptoss20b_verified_comparisons_gpu0_5_20260915/**/*.txt',
        'mica_frozen_act_recovery_20260826/qwen36_35b_a3b/swe*/unresolved.json',
    ],
    'reconciliation': [
        'mica_qwen36_lite_new_l1_20260922/*official*.json',
        'mica_qwen36_lite_new_l1_20260922/**/official_eval/*/status.json',
        'mica_qwen36_lite_new_l1_20260922/**/official_eval/**/status/*.json',
        'mica_qwen36_after_baseline_20260801/latest/**/status.jsonl',
        'mica_qwen36_comparisons_corrected_20260808/**/official*/**/status.jsonl',
        'mica_methods_full150_20260905/*/*/swe_verified/**/status.json',
        'mica_methods_full150_20260905/qwen36_35b_a3b/*/swe_lite/**/*status*.json*',
        'mica_l1_agentracer_audit_20260916/*regraded.json',
        'mica_new_verified_mini_matrix_20260917/*/*status.json',
        'mica_new_verified_mini_matrix_20260917/*/*manifest.json',
        'mica_new_verified_mini_matrix_20260917/*/test/*/generation/results.jsonl',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/audits/*/*.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/audits/*/fresh_official_eval/*/status.json',
        'gptoss20b_verified_mini50_closure_20260910/**/*.jsonl',
        'gptoss20b_verified_mini50_closure_20260910/**/status.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/EXPERIMENT_TERMINAL.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/EXPERIMENT_TERMINAL.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/TEST150_LIVE_STATUS.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/status.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/official/*/lane*/official_eval/*/status.json',
    ],
    'four_b': [
        f'{ARCHIVE}/yingboyun_qwen35_4b_new_mica_20260916/new_l1_*/merged/generation/results.jsonl',
    ],
    'reconciliation_closure': [
        'mica_new_verified_mini_matrix_20260917/*/jobs/*/*/result.json',
        'mica_new_verified_mini_matrix_20260917/*/l1_jobs/*/*/result.json',
        'mica_new_verified_mini_matrix_20260917/*/test/*/generation/summary.json',
        'mica_new_verified_mini_matrix_20260915/gptoss20b/test/*/generation/summary.json',
        'mica_new_verified_mini_matrix_20260915/gptoss20b/overnight_20260917/*.json',
        'mica_new_verified_mini_matrix_20260915/gptoss20b/test/**/status.json',
        'qwen35_9b_verified_mini50_pure_closure_20260917/results/**/*.json*',
        'qwen35_9b_verified_mini50_pure_closure_20260917/status.json',
        'qwen35_9b_verified_mini50_pure_closure_20260917/protocol.json',
        'gptoss_lite_sensitivity_138_20260928/act_steps_progress.json',
        'gptoss_lite_sensitivity_138_20260928/results_summary.*',
    ],
    'last_sources': [
        f'{ARCHIVE}/qwen36_lite_new_l1_cpu_official_eval_20260923/manifest.json',
        f'{ARCHIVE}/qwen36_lite_new_l1_cpu_official_eval_20260923/evaluation/*/models/*/status/*.json',
        'mica_skills_training_mini50_20260824/qwen*_train350/swe_verified/frozen_manifest.json',
        'mica_skills_training_mini50_20260824/qwen*_train350/swe_verified/skills/*/skill.json',
        'mica_skills_training_mini50_20260824/qwen*_train350/swe_verified/skills/*/description.md',
    ],
    'release_extras': [
        'qwen36_full_baseline_queue_20260728/eval/lite_official/*/status.json',
        'qwen36_full_baseline_queue_20260728/eval/verified_official/*/status.json',
        'gptoss_l1_ablation_v2_20261010/code/scripts/run_ca_rewind_loop.py',
        'gptoss_l1_ablation_v2_20261010/code/mica/evaluation/method_contracts.py',
        'gptoss_l1_ablation_v2_20261010/policy.py',
        'gptoss_l1_feedback_20261125/policy.py',
        'mica_auto_l3_optimizer_20260927/rounds/r0016/code/method_notes.md',
        'mica_auto_l3_optimizer_20260927/rounds/r0016/code/l3_v3_injector.py',
        'mica_new_verified_mini_matrix_20260920/qwen35_4b/artifacts/**/frozen_manifest.json',
        'mica_new_verified_mini_matrix_20260920/qwen35_4b/artifacts/**/skills/*/skill.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/artifacts/**/frozen_manifest.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/artifacts/**/skills/*/skill.json',
    ],
    'remaining': [
        'qwen35_9b_full_baseline_20260801/eval/verified_official/*/status.json',
        'qwen35_9b_full_baseline_20260801/eval/verified_tail5_20260917/*/status.json',
        'mica_qwen36_after_baseline_20260801/latest/arms/*/*/official_eval/*/status.json',
        'mica_qwen36_after_baseline_20260801/latest/arms/*/*/official_eval/status.jsonl',
        'mica_new_verified_mini_matrix_20260917/qwen36_35b_a3b/jobs/*/*/attempt-*/official_eval/*/status.json',
        'mica_new_verified_mini_matrix_20260917/qwen35_9b/l1_jobs/*/*/attempt-*/official_eval/*/status.json',
        'mica_new_verified_mini_matrix_20260915/gptoss20b/test/*/generation/results.jsonl',
        'mica_l2_autoevolve_20261015/gpu45_r20_lite_20261031/MERGED_LITE_RESULTS.json',
        'mica_l2_autoevolve_20261015/r20_verified_validity_retry_20261101/MERGED_RESULTS.json',
        'mica_l2_autoevolve_20261015/qwen36_r20_transfer_20261103/MERGED_RESULTS.json',
        'mica_l2_autoevolve_20261015/rounds/r0020/code/l2_policy.py',
        'mica_l2_autoevolve_20261015/rounds/r0020/code/method_notes.md',
        f'{COMPARISONS}/*/frozen/manifest.json',
        f'{COMPARISONS}/*/official_eval/evaluation/manual_overrides/*.json',
        f'{ARCHIVE}/yingboyun_qwen35_4b_new_mica_20260916/new_l2_official_eval/evaluation/models/*/status/*.json',
    ],
    'followup': [
        'qwen35_4b_verified_mini50_pure_20260920/jobs/*/*/attempt-*/official_eval/*/status.json',
        'qwen35_9b_verified_mini50_pure_closure_20260917/jobs/*/*/attempt-*/official_eval/*/status.json',
        'mica_new_verified_mini_matrix_20260920/*/l1_jobs/*/*/attempt-*/official_eval*/*/status.json',
        'mica_new_verified_mini_matrix_20260917/*/l1_llmjudge_blind_pure_fallback_v1_20260920/official_eval/*/status.json',
        'mica_qwen36_lite_new_l1_20260922/*/*/*/official_eval/*/status.json',
        'mica_qwen36_lite_new_l1_20260922/*/*/*/generation/results.jsonl',
        'mica_l3_own_regression_retry_20261007/runs/*/wave*/*/eval*/official_eval/*/status.json',
        'mica_l3_own_regression_retry_20261007/runs/*/wave*/*/official_summary.json',
        'qwen35_9b_swe_lite_full300/current/*/*/status.json',
        'qwen35_9b_swe_lite_full300/current/*/status/*.json',
        'gptoss_sensitivity_current_official_20261008/*/*/status.json',
        'code_ready/data/splits/skills_train_mini50_protocol_20260824/swe*.txt',
        'code_ready/data/splits/skills_train_mini50_protocol_20260824/manifest.json',
    ],
    'additional': [
        'gptoss20b_swe_verified_full500_20260901/eval/verified_official/*/status.json',
        'qwen35_4b_swe_verified_full500_20260907/eval/verified_official/*/status.json',
        'qwen35_9b_swe_lite_full300/current/**/status/*.json',
        'qwen35_9b_swe_lite_full300/current/**/status.json',
        'qwen35_4b_verified_mini50_pure_20260920/jobs/*/*/attempt-*/official_eval/status.json',
        'qwen35_9b_verified_mini50_pure_closure_20260917/jobs/*/*/attempt-*/official_eval/status.json',
        'mica_new_verified_mini_matrix_20260917/*/jobs/*/*/attempt-*/official_eval/status.json',
        'mica_new_verified_mini_matrix_20260920/*/l1_jobs/*/*/attempt-*/official_eval/status.json',
        'mica_new_verified_mini_matrix_20260920/*/l1_final_selection_revalidation_v3_pytest_reporting/**/*.json',
        'gptoss20b_verified_comparisons_gpu0_5_20260915/singletons/*/*/*/status.json',
        'adamast_verified_mini50_20260923/*/*/official_eval/*/status.json',
        'adamast_verified_mini50_20260923/*/*/eval*/official_eval/*/status.json',
        'adamast_lite_qwen35_9b_20261007/*/official_eval/*/status.json',
        'mica_auto_l3_optimizer_20260927/rounds/r0016/r0016_campaign/verified_comparison.*',
        'gptoss_sensitivity_current_official_20261008/status.json',
        'gptoss_sensitivity_current_official_20261008/official/*/lane*/official_eval/*/status.json',
        f'{ARCHIVE}/yingboyun_qwen35_4b_new_mica_20260916/*/generation/results.jsonl',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923/*/generation/results.jsonl',
        f'{ARCHIVE}/yingboyun_gptoss20b_paired_feedback_20260915/l1_agentracer_empty_patch_retry/attempt1/merged/generation/results.jsonl',
    ],
    'training': [
        'mica_skills_training_frozen_splits_20260816/*/swe*/**/frozen_manifest.json',
        'mica_skills_training_frozen_splits_20260816/*/swe*/**/skills/*/skill.json',
        'mica_skills_training_mini50_20260915/*/swe*/**/frozen_manifest.json',
        'mica_skills_training_mini50_20260915/*/swe*/**/skills/*/skill.json',
        f'{ARCHIVE}/yingboyun_lite_skills_training/artifacts/*/*/frozen_manifest.json',
        f'{ARCHIVE}/yingboyun_lite_skills_training/artifacts/*/*/skills/*/skill.json',
        f'{ARCHIVE}/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/*/*/frozen_manifest.json',
        f'{ARCHIVE}/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/*/*/skills/*/skill.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_new_l1_20260919/skills_training/artifacts/*/*/frozen_manifest.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_new_l1_20260919/skills_training/artifacts/*/*/skills/*/skill.json',
        'mica_l3_r0016_lite_four_20261002/knowledge/**/*',
        'mica_l3_own_dataset_r0016_20261004/runs/*/knowledge/**/*',
        'mica_l3_own_dataset_r0016_20261004/knowledge/**/*',
    ],
    'paired': [
        f'{COMPARISONS}/*/frozen/diagnoses/*.jsonl',
        f'{COMPARISONS}/*/arms/*/generation/results.jsonl',
        f'{COMPARISONS}/*/official_eval/evaluation/models/*/status/*.json',
        f'{GPT_PAIRED}/*/generation/results.jsonl',
        f'{GPT_PAIRED}/*/official_eval/evaluation/models/*/status/*.json',
        f'{GPT_OLD}/formal_l1/generation/results.jsonl',
        f'{GPT_OLD}/formal_l1/official_eval/evaluation/models/*/status/*.json',
        f'{GPT_OLD}/formal_online/official_eval/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_lite_official_eval/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_qwen35_4b_new_mica_20260916/new_l1_official_eval/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923/official_eval/evaluation/models/*/status/*.json',
        f'{ARCHIVE}/yingboyun_adamast_lite_20260923/*/official_eval/models/*/status/*.json',
    ],
    'ablation': [
        f'{ABLATION}/plan.json', f'{ABLATION}/FINAL_RESULTS_20261011.json',
        f'{ABLATION}/results/*/*/terminal.json', f'{ABLATION}/results/*/*/generation/results.jsonl',
        f'{ABLATION}/results/*/*/measurement_audit.jsonl', f'{ABLATION}/results/*/*/sdk_delivery.jsonl',
        f'{ABLATION}/official/*/lane*/official_eval/*/status.json',
        f'{RETRY}/rank_retry_status.json', f'{RETRY}/rank_retry_plan_20261126.json', f'{RETRY}/plan.json',
        f'{RETRY}/official/*/lane*/official_eval/*/status.json', f'{RETRY}/results/*/*/terminal.json',
    ],
    'benchmarks': [
        'code_ready/data/splits/lite*json', 'code_ready/data/splits/verified*json',
        'code_ready/data/splits/*/*/*.json',
        'gptoss20b_swe_verified_full500_20260901/eval/*/status.json',
        'qwen35_4b_swe_verified_full500_20260907/eval/*/status.json',
        'qwen35_4b_swe_verified_tail4_20260920/eval/*/status.json',
        'qwen36_act_only_strict_repair_20260814/swe*/eval/*/status.json',
        'qwen35_9b_full_baseline_20260801/swe*/eval/*/status.json',
        'qwen35_9b_lite_baseline_closure_20260909/*/*/status.json',
        'qwen35_9b_verified_mini50_baseline_closure_20260909/*/*/status.json',
        'mica_frozen_act_*/*/swe*/initial_eval/*/status.json',
        'mica_frozen_act_*/*/swe*/frozen_manifest.json',
        'mica_fullset_methods_20260810/*/act_only/swe*/official/status.jsonl',
        'mica_methods_mini50_strict_20260910/*/*/swe_verified/recovery_eval/*/status.json',
        'gptoss20b_verified_comparisons_gpu0_5_20260915/*/*/*/status.json',
        'qwen35_4b_verified_mini50_pure_20260920/*/*/*/status.json',
        'qwen35_9b_verified_mini50_pure_closure_20260917/*/*/*/status.json',
        'adamast_verified_mini50_20260923/*/*/*/status.json',
        'adamast_lite_qwen35_9b_20261007/*/*/status.json',
        'mica_qwen36_lite_new_l1_20260922/cpu_official_eval_export_20260923/**/*.json',
        'mica_qwen36_lite_new_l1_20260922/*/generation/results.jsonl',
        'mica_l3_r0016_lite_four_20261002/historical_baseline_reference.json',
        'mica_l3_r0016_lite_four_20261002/campaign_summary.json',
        'mica_l3_r0016_lite_four_20261002/lite_v3_r0016_*/eval*/official_eval/*/status.json',
        'mica_auto_l3_optimizer_20260927/rounds/r0016/r0016_campaign/*/eval*/official_eval/*/status.json',
        'mica_l3_own_dataset_r0016_20261004/current_own_L3_comparison.json',
        'mica_l3_own_dataset_r0016_20261004/runs/*/*/eval*/official_eval/*/status.json',
        'mica_l3_own_regression_retry_20261007/selection_manifest.json',
        'mica_l3_own_regression_retry_20261007/progress.json',
        'mica_l3_own_regression_retry_20261007/runs/*/*/eval*/official_eval/*/status.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/plan.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/status.json',
        'gptoss_l1_full_retry_then_test150_steps_20261011/test150_steps/official/*/lane*/official_eval/*/status.json',
    ],
}


def archive(group):
    seen = set()
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as output:
        def add(path):
            if path not in seen and path.is_file() and not path.is_symlink():
                seen.add(path)
                suffix = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'disk4/'+str(path.relative_to('/new_disk4'))
                output.add(path, arcname='138/' + suffix, recursive=False)

        for pattern in PATTERNS[group]:
            hits = 0
            for path in ROOT.glob(pattern):
                if any(part.lower().startswith(('gaia', 'hybridgym')) for part in path.parts):
                    continue
                add(path)
                hits += 1
            print(f'{hits:5d} {pattern}', file=sys.stderr, flush=True)
        if group == 'release_extras':
            ledger = Path('/new_disk4/jiayue_pu/MICA/mica_project/data/evaluation/generated_inventory_20260731/case_ledger.jsonl')
            with ledger.open() as stream:
                for line in stream:
                    record = json.loads(line)
                    if record.get('dataset') not in {'SWE-bench-Lite','SWE-bench-Verified'}:
                        continue
                    location = Path(record.get('evaluation_source') or '/')
                    if location.name == 'status.json' and (location.is_relative_to(ROOT) or location.is_relative_to('/new_disk4/jiayue_pu/MICA')):
                        add(location)
            print(f'{len(seen)} files after extracting primary official verdicts from historical inventory',file=sys.stderr,flush=True)


def archive_ying():
    root = Path('/root')
    experiment = 'data/mica_experiments'
    patterns = [
        f'{experiment}/yingboyun_lite_official_eval/evaluation/models/*/status/*.json',
        f'{experiment}/yingboyun_lite_comparison_methods/*/frozen/manifest.json',
        f'{experiment}/yingboyun_lite_comparison_methods/*/official_eval/evaluation/models/*/status/*.json',
        f'{experiment}/yingboyun_qwen35_4b_new_mica_20260916/new_l1_official_eval/evaluation/models/*/status/*.json',
        f'{experiment}/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923/official_eval/evaluation/models/*/status/*.json',
        f'{experiment}/yingboyun_qwen35_9b_l1_*/**/summary.json',
        f'{experiment}/yingboyun_qwen35_9b_l1_*/**/oracle_best_case_ledger.jsonl',
        f'{experiment}/yingboyun_adamast_lite_20260923/*/official_eval/models/*/status/*.json',
        'data1/experiments/qwen35_9b_l1_v5_pure_success_gate_20260924/gate_decision.json',
        'data1/experiments/qwen35_9b_l1_v5_retention_official_eval_20260924/*/evaluation/models/*/status/*.json',
        'data1/experiments/qwen36_35b_a3b_new_l1_20260921/completion_20260930/official_eval/models/*/status/*.json',
        'data1/experiments/qwen36_35b_a3b_new_l1_20260921/completion_20260930/official_eval/summary.json',
    ]
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as output:
        for pattern in patterns:
            paths = sorted(p for p in root.glob(pattern) if p.is_file() and not p.is_symlink())
            for path in paths:
                output.add(path, arcname=f'yingboyun/root/{path.relative_to(root)}', recursive=False)
            print(f'{len(paths):5d} {pattern}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'ying_direct':
        archive_ying()
    else:
        archive(sys.argv[1])
