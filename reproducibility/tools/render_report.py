"""Render paper tables from the same CSV published in the release candidate."""
from verify_release import read
from analyze import OUT

BACKENDS = {'agentracer':'AgentTracer','llmjudge':'LLM-as-Judge'}
TYPES = {'incomplete_or_incorrect_semantics':'语义错误或修复不完整',
         'invalid_code_or_dependency':'无效代码或依赖',
         'mixed':'多类标记', 'tool_invocation_or_edit_application':'工具调用或编辑未生效',
         'unattributed':'定位器未给出有效归因', 'unclassified':'原因未归类',
         'wrong_target_or_context':'目标或上下文错误', 'verification_or_premature_finish':'验证不足或过早提交'}


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def rate(row):
    return f"{float(row['change_pct']):.2f}%" if row['change_pct'] else '—'


def render():
    sections = ['# MICA 新增实验统计和归档\n',
                '统计对象为 SWE-bench Lite 与 SWE-bench Verified。四模型的正式测试分母采用对应冻结的 Lite test150 和 Verified-mini test50。Lite 300 与 Verified 500 的全量 baseline 库存另列。HybridGym 不在本批范围内。']
    roots = read('root_step_summary')
    sections += ['## 根因 step 改变率',
                 table(['模型','版本','Monitor','有效配对/候选','改变数','比例'],
                       [(r['model'],r['protocol'],BACKENDS[r['backend']], f"{r['paired']}/{r['expected']}",
                        r['changed'],rate(r)) for r in roots]),
                 '同一任务及轨迹上按 step UUID 匹配，并核对 step index。旧 L1 取 `candidate_analyses` 首项并与实际选中 UUID 对齐。新 L1 取冻结定位结果。Qwen3.5-9B 的原对照定位从纯方法第一轮反馈提取，后续轮次已使用重做轨迹。无有效归因的 fallback 当作缺失定位，逐例记录。改变率衡量位置差异，定位质量需要独立根因标注。']
    groups = read('error_type_gain')
    sections += ['## 按错误类型拆分的增益',
                 table(['Monitor','错误类型','配对/候选','仅定位 solved','完整组 solved','恢复/回退','净增益（pp）'],
                       [(BACKENDS[r['backend']],TYPES[r['error_type']],f"{r['pairs']}/{r['target']}",
                         r['control_resolved'],r['mica_resolved'],f"{r['recovered']}/{r['regressed']}",
                         f"{float(r['delta_pp']):+.2f}" if r['delta_pp'] else '—')
                        for r in groups if r['arm']=='mi_skills']),
                 '范围为 GPTOSS-20B SWE-Lite 消融 v2。按同一 monitor 的原始冻结原因做事后、结果独立的规则编码，归类不读取 resolved 标签。单一标记归入对应类，多类标记保留为 mixed。缺少有效归因与存在诊断但没有命中规则分别保留。原 `error_type` 与归类结果并存。这里的类别来自 monitor 诊断，尚无人工双标和一致性估计。',
                 '分类借鉴 TRAIL 的 span 层任务定位、工具和系统执行、输出生成，以及 MAST 的任务验证。AdaMAST 提供从轨迹提炼可复核证据模式的原则。MICA 对应到错误文件/类/API、工具调用与编辑失败、无效代码或依赖、语义修复不完整、验证不足与过早提交。 [TRAIL](https://arxiv.org/html/2505.08638v3) [MAST](https://arxiv.org/abs/2503.13657) [AdaMAST](https://arxiv.org/abs/2607.16387)',
                 '完整表为 `results/error_type_gain.csv`，包含 MI-only、Skills-only、LLM-only、完整组和两个相似度阈值。`results/probe_recording_strata.csv` 按 attention、hidden-state norm 和 top-k logits entropy 在第一份测量审计中实际记录的来源分层。探针在一个 case 中可以重叠，记录事件不等于反馈消费。没有单探针开关的随机配对，因此这里只报告观测分层。']
    timing = read('runtime_overhead')
    sections += ['## 额外耗时',
                 table(['Monitor','MI+Skills对照范围','配对','控制均值（秒）','完整组均值（秒）','平均差（秒）','总耗时增量'],
                       [(BACKENDS[r['backend']], '实际轮数相同' if r['same_round_only']=='True' else '同预算',
                         r['pairs'], f"{float(r['control_mean_s']):.2f}", f"{float(r['mica_mean_s']):.2f}",
                         f"{float(r['mean_delta_s']):+.2f}",f"{float(r['increase_pct']):+.2f}%")
                        for r in timing if r['arm']=='mi_skills']),
                 '使用 runner 的 `elapsed_total_s` 和同一冻结定位摘要、原始轨迹及同预算配置。相对增量等于 `sum(完整组秒数)/sum(对照秒数)-1`。该时钟覆盖 case 内实际恢复执行与内置回合验证，独立最终 CPU 官方评估在其之后。对照臂也装有审计探针，故该差值估计开启 MI/skills 指导后的 case 级净变化。各 arm 绝对不含探针对照、探针独占耗时以及 GPU·秒缺乏同口径计时。',
                 '实际轮数相同是敏感性切片，实际轮数本身可能受反馈影响。旧版原始 monitor 与生产 L1 的耗时另存 `results/historical_runtime_summary.csv`，其精度存在 bf16 与 mxfp4 差异。']
    sections += ['## 完整清单与数据筛选',
                 '- `results/benchmark_summary.csv` 与 `results/benchmark_case_outcomes.csv` 对应。`official_resolved`、`official_unresolved`、`other_or_missing` 独立保留。全量或测试成绩以目标分母计算。失败子集方法只计算在原失败上恢复的案例，合并成绩复用该冻结 baseline 的原成功。Qwen3.5-4B Lite 中因无可用轨迹排除 `sympy__sympy-13895`，恢复分母 75。',
                 '- `results/root_step_cases.csv`、`results/ablation_pairs.csv` 提供 inclusion 与 exclusion。按错误类型和耗时分析要求两臂同 case、同冻结定位和轨迹、均有二元结果。耗时还要求可验证运行、正秒数和实际轮次。非二元、缺失与冲突保留记录但不计配对。',
                 '- `results/ablation_case_outcomes.csv` 保留全部计划 case，包括空补丁和技术失败。每个 arm 的失败子集分母仍为 106。历次定向补跑有单独 `rank_retry_summary.csv` 和逐例官方结果。两轮累计不替换单预算结果。',
                 '- L3 全量单次与额外预算累计独立记录。累计只纳入正式补跑记录列出的 baseline 成功回退案例，通过原始逐例 verdict 检查。L2 r20 已归档的追加有效性队列及阈值迁移说明在 `l2_r20_archived_results.csv`。',
                 '- 138 现有单 case 证据、迁移目录及本地逐例副本已归档。147 已连接，可读项目目录中尚无可验证归属于同一 MICA 协议的文件。已知但暂未找到的正式版本逐例结果需要补源，会议快照数字保留在其原文件。']
    sections += ['## 冻结测试与累计结果',
                 table(['数据集','模型','方法','实际范围','确认通过/目标','缺失或非二元','测试集已确认通过'],
                       [(r['dataset'],r['model'],r['method'],r['cohort'],
                         f"{r['official_resolved']}/{r['target']}",r['other_or_missing'],
                         r['test_resolved_or_known_lower_bound'] or '—') for r in read('benchmark_summary')]),
                 '表内 `official_resolved=0` 且 `other_or_missing=target` 表示无可用二元评估覆盖。失败子集完全无覆盖时，合并列只反映冻结 baseline 的已确认下界。']
    (OUT.parent/'REPORT.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    render()
