# MICA 新增实验统计和归档


统计对象为 SWE-bench Lite 与 SWE-bench Verified。四模型的正式测试分母采用对应冻结的 Lite test150 和 Verified-mini test50。Lite 300 与 Verified 500 的全量 baseline 库存另列。HybridGym 不在本批范围内。

## 根因 step 改变率

| 模型 | 版本 | Monitor | 有效配对/候选 | 改变数 | 比例 |
| --- | --- | --- | --- | --- | --- |
| GPTOSS-20B | old_L1 | AgentTracer | 98/106 | 82 | 83.67% |
| GPTOSS-20B | old_L1 | LLM-as-Judge | 106/106 | 84 | 79.25% |
| GPTOSS-20B | frozen_L1 | AgentTracer | 98/106 | 0 | 0.00% |
| GPTOSS-20B | frozen_L1 | LLM-as-Judge | 106/106 | 0 | 0.00% |
| Qwen3.5-4B | frozen_L1 | AgentTracer | 75/75 | 0 | 0.00% |
| Qwen3.5-4B | frozen_L1 | LLM-as-Judge | 75/75 | 0 | 0.00% |
| Qwen3.5-9B | frozen_L1 | AgentTracer | 88/90 | 0 | 0.00% |
| Qwen3.5-9B | frozen_L1 | LLM-as-Judge | 90/90 | 0 | 0.00% |

同一任务及轨迹上按 step UUID 匹配，并核对 step index。旧 L1 取 `candidate_analyses` 首项并与实际选中 UUID 对齐。新 L1 取冻结定位结果。Qwen3.5-9B 的原对照定位从纯方法第一轮反馈提取，后续轮次已使用重做轨迹。无有效归因的 fallback 当作缺失定位，逐例记录。改变率衡量位置差异，定位质量需要独立根因标注。

## 按错误类型拆分的增益

| Monitor | 错误类型 | 配对/候选 | 仅定位 solved | 完整组 solved | 恢复/回退 | 净增益（pp） |
| --- | --- | --- | --- | --- | --- | --- |
| AgentTracer | 语义错误或修复不完整 | 18/20 | 3 | 6 | 4/1 | +16.67 |
| AgentTracer | 无效代码或依赖 | 11/11 | 1 | 1 | 0/0 | +0.00 |
| AgentTracer | 多类标记 | 2/2 | 0 | 0 | 0/0 | +0.00 |
| AgentTracer | 工具调用或编辑未生效 | 5/6 | 1 | 1 | 0/0 | +0.00 |
| AgentTracer | 定位器未给出有效归因 | 7/8 | 0 | 1 | 1/0 | +14.29 |
| AgentTracer | 原因未归类 | 42/54 | 9 | 9 | 5/5 | +0.00 |
| AgentTracer | 目标或上下文错误 | 5/5 | 1 | 1 | 0/0 | +0.00 |
| LLM-as-Judge | 语义错误或修复不完整 | 9/12 | 0 | 0 | 0/0 | +0.00 |
| LLM-as-Judge | 无效代码或依赖 | 6/8 | 2 | 1 | 0/1 | -16.67 |
| LLM-as-Judge | 多类标记 | 7/9 | 2 | 2 | 0/0 | +0.00 |
| LLM-as-Judge | 工具调用或编辑未生效 | 10/14 | 3 | 2 | 0/1 | -10.00 |
| LLM-as-Judge | 原因未归类 | 48/51 | 8 | 10 | 4/2 | +4.17 |
| LLM-as-Judge | 验证不足或过早提交 | 4/5 | 2 | 1 | 0/1 | -25.00 |
| LLM-as-Judge | 目标或上下文错误 | 5/7 | 0 | 1 | 1/0 | +20.00 |

范围为 GPTOSS-20B SWE-Lite 消融 v2。按同一 monitor 的原始冻结原因做事后、结果独立的规则编码，归类不读取 resolved 标签。单一标记归入对应类，多类标记保留为 mixed。缺少有效归因与存在诊断但没有命中规则分别保留。原 `error_type` 与归类结果并存。这里的类别来自 monitor 诊断，尚无人工双标和一致性估计。

分类借鉴 TRAIL 的 span 层任务定位、工具和系统执行、输出生成，以及 MAST 的任务验证。AdaMAST 提供从轨迹提炼可复核证据模式的原则。MICA 对应到错误文件/类/API、工具调用与编辑失败、无效代码或依赖、语义修复不完整、验证不足与过早提交。 [TRAIL](https://arxiv.org/html/2505.08638v3) [MAST](https://arxiv.org/abs/2503.13657) [AdaMAST](https://arxiv.org/abs/2607.16387)

完整表为 `results/error_type_gain.csv`，包含 MI-only、Skills-only、LLM-only、完整组和两个相似度阈值。`results/probe_recording_strata.csv` 按 attention、hidden-state norm 和 top-k logits entropy 在第一份测量审计中实际记录的来源分层。探针在一个 case 中可以重叠，记录事件不等于反馈消费。没有单探针开关的随机配对，因此这里只报告观测分层。

## 额外耗时

| Monitor | MI+Skills对照范围 | 配对 | 控制均值（秒） | 完整组均值（秒） | 平均差（秒） | 总耗时增量 |
| --- | --- | --- | --- | --- | --- | --- |
| AgentTracer | 同预算 | 90 | 619.54 | 652.04 | +32.50 | +5.25% |
| AgentTracer | 实际轮数相同 | 35 | 573.70 | 610.22 | +36.52 | +6.37% |
| LLM-as-Judge | 同预算 | 89 | 637.61 | 650.13 | +12.52 | +1.96% |
| LLM-as-Judge | 实际轮数相同 | 46 | 618.35 | 731.43 | +113.08 | +18.29% |

使用 runner 的 `elapsed_total_s` 和同一冻结定位摘要、原始轨迹及同预算配置。相对增量等于 `sum(完整组秒数)/sum(对照秒数)-1`。该时钟覆盖 case 内实际恢复执行与内置回合验证，独立最终 CPU 官方评估在其之后。对照臂也装有审计探针，故该差值估计开启 MI/skills 指导后的 case 级净变化。各 arm 绝对不含探针对照、探针独占耗时以及 GPU·秒缺乏同口径计时。

实际轮数相同是敏感性切片，实际轮数本身可能受反馈影响。旧版原始 monitor 与生产 L1 的耗时另存 `results/historical_runtime_summary.csv`，其精度存在 bf16 与 mxfp4 差异。

## 完整清单与数据筛选

- `results/benchmark_summary.csv` 与 `results/benchmark_case_outcomes.csv` 对应。`official_resolved`、`official_unresolved`、`other_or_missing` 独立保留。全量或测试成绩以目标分母计算。失败子集方法只计算在原失败上恢复的案例，合并成绩复用该冻结 baseline 的原成功。Qwen3.5-4B Lite 中因无可用轨迹排除 `sympy__sympy-13895`，恢复分母 75。

- `results/root_step_cases.csv`、`results/ablation_pairs.csv` 提供 inclusion 与 exclusion。按错误类型和耗时分析要求两臂同 case、同冻结定位和轨迹、均有二元结果。耗时还要求可验证运行、正秒数和实际轮次。非二元、缺失与冲突保留记录但不计配对。

- `results/ablation_case_outcomes.csv` 保留全部计划 case，包括空补丁和技术失败。每个 arm 的失败子集分母仍为 106。历次定向补跑有单独 `rank_retry_summary.csv` 和逐例官方结果。两轮累计不替换单预算结果。

- L3 全量单次与额外预算累计独立记录。累计只纳入正式补跑记录列出的 baseline 成功回退案例，通过原始逐例 verdict 检查。L2 r20 已归档的追加有效性队列及阈值迁移说明在 `l2_r20_archived_results.csv`。

- 138 现有单 case 证据、迁移目录及本地逐例副本已归档。147 已连接，可读项目目录中尚无可验证归属于同一 MICA 协议的文件。已知但暂未找到的正式版本逐例结果需要补源，会议快照数字保留在其原文件。

## 冻结测试与累计结果

| 数据集 | 模型 | 方法 | 实际范围 | 确认通过/目标 | 缺失或非二元 | 测试集已确认通过 |
| --- | --- | --- | --- | --- | --- | --- |
| lite | GPTOSS-20B | Baseline full inventory | full_dataset | 83/300 | 0 | — |
| lite | GPTOSS-20B | Baseline test | frozen_test | 44/150 | 0 | — |
| verified | GPTOSS-20B | Baseline full inventory | full_dataset | 219/500 | 2 | — |
| verified | GPTOSS-20B | Baseline test | frozen_test | 17/50 | 0 | — |
| lite | Qwen3.6-35B-A3B | Baseline full inventory | full_dataset | 155/300 | 14 | — |
| lite | Qwen3.6-35B-A3B | Baseline test | frozen_test | 86/150 | 0 | — |
| verified | Qwen3.6-35B-A3B | Baseline full inventory | full_dataset | 256/500 | 79 | — |
| verified | Qwen3.6-35B-A3B | Baseline test | frozen_test | 27/50 | 0 | — |
| lite | Qwen3.5-4B | Baseline full inventory | full_dataset | 140/300 | 0 | — |
| lite | Qwen3.5-4B | Baseline test | frozen_test | 74/150 | 0 | — |
| verified | Qwen3.5-4B | Baseline full inventory | full_dataset | 262/500 | 3 | — |
| verified | Qwen3.5-4B | Baseline test | frozen_test | 22/50 | 0 | — |
| lite | Qwen3.5-9B | Baseline full inventory | full_dataset | 112/300 | 0 | — |
| lite | Qwen3.5-9B | Baseline test | frozen_test | 60/150 | 0 | — |
| verified | Qwen3.5-9B | Baseline full inventory | full_dataset | 207/500 | 3 | — |
| verified | Qwen3.5-9B | Baseline test | frozen_test | 16/50 | 0 | — |
| lite | GPTOSS-20B | AgentTracer | baseline_failure_subset | 11/106 | 0 | 55 |
| lite | GPTOSS-20B | LLM-as-Judge | baseline_failure_subset | 15/106 | 0 | 59 |
| lite | GPTOSS-20B | AdaMAST | baseline_failure_subset | 5/106 | 0 | 49 |
| lite | GPTOSS-20B | L1-AgentTracer | baseline_failure_subset | 18/106 | 0 | 62 |
| lite | GPTOSS-20B | L1-LLMJudge | baseline_failure_subset | 19/106 | 0 | 63 |
| lite | GPTOSS-20B | old_L1 | baseline_failure_subset | 14/106 | 0 | 58 |
| lite | GPTOSS-20B | old_L2 | all_test_single_run | 15/150 | 0 | 15 |
| lite | GPTOSS-20B | old_L3 | all_test_single_run | 24/150 | 0 | 24 |
| lite | GPTOSS-20B | L3 generalized r0016 | all_test_single_run | 50/150 | 0 | 50 |
| lite | GPTOSS-20B | L3 self-experience r0016 | all_test_single_run | 56/150 | 0 | 56 |
| lite | GPTOSS-20B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 64/150 | 0 | 64 |
| verified | GPTOSS-20B | AdaMAST | baseline_failure_subset | 6/33 | 4 | 23 |
| verified | GPTOSS-20B | AgentTracer | baseline_failure_subset | 2/33 | 0 | 19 |
| verified | GPTOSS-20B | LLM-as-Judge | baseline_failure_subset | 4/33 | 0 | 21 |
| verified | GPTOSS-20B | L3 generalized r0016 | all_test_single_run | 20/50 | 0 | 20 |
| verified | GPTOSS-20B | L3 self-experience r0016 | all_test_single_run | 20/50 | 1 | 20 |
| verified | GPTOSS-20B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 21/50 | 1 | 21 |
| lite | Qwen3.6-35B-A3B | AgentTracer | baseline_failure_subset | 15/64 | 2 | 101 |
| lite | Qwen3.6-35B-A3B | LLM-as-Judge | baseline_failure_subset | 11/64 | 0 | 97 |
| lite | Qwen3.6-35B-A3B | AdaMAST | baseline_failure_subset | 4/64 | 0 | 90 |
| lite | Qwen3.6-35B-A3B | L1-AgentTracer (archived eval) | baseline_failure_subset | 12/64 | 36 | 98 |
| lite | Qwen3.6-35B-A3B | L1-LLMJudge (archived eval) | baseline_failure_subset | 14/64 | 24 | 100 |
| lite | Qwen3.6-35B-A3B | L1-AgentTracer | baseline_failure_subset | 19/64 | 0 | 105 |
| lite | Qwen3.6-35B-A3B | L1-LLMJudge | baseline_failure_subset | 20/64 | 0 | 106 |
| lite | Qwen3.6-35B-A3B | L3 generalized r0016 | all_test_single_run | 92/150 | 0 | 92 |
| lite | Qwen3.6-35B-A3B | L3 self-experience r0016 | all_test_single_run | 85/150 | 0 | 85 |
| lite | Qwen3.6-35B-A3B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 92/150 | 0 | 92 |
| verified | Qwen3.6-35B-A3B | AdaMAST | baseline_failure_subset | 5/23 | 0 | 32 |
| verified | Qwen3.6-35B-A3B | AgentTracer | baseline_failure_subset | 3/23 | 0 | 30 |
| verified | Qwen3.6-35B-A3B | LLM-as-Judge | baseline_failure_subset | 3/23 | 0 | 30 |
| verified | Qwen3.6-35B-A3B | L3 generalized r0016 | all_test_single_run | 28/50 | 0 | 28 |
| verified | Qwen3.6-35B-A3B | L3 self-experience r0016 | all_test_single_run | 30/50 | 0 | 30 |
| verified | Qwen3.6-35B-A3B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 30/50 | 0 | 30 |
| lite | Qwen3.5-4B | AgentTracer | baseline_failure_subset | 6/75 | 0 | 80 |
| lite | Qwen3.5-4B | LLM-as-Judge | baseline_failure_subset | 4/75 | 0 | 78 |
| lite | Qwen3.5-4B | AdaMAST | baseline_failure_subset | 7/75 | 0 | 81 |
| lite | Qwen3.5-4B | L1-AgentTracer | baseline_failure_subset | 9/75 | 0 | 83 |
| lite | Qwen3.5-4B | L1-LLMJudge | baseline_failure_subset | 9/75 | 0 | 83 |
| lite | Qwen3.5-4B | L2 AgentTracer (earlier variant) | all_test_single_run | 51/150 | 1 | 51 |
| lite | Qwen3.5-4B | L2 LLMJudge (earlier variant) | all_test_single_run | 47/150 | 0 | 47 |
| lite | Qwen3.5-4B | L3 generalized r0016 | all_test_single_run | 61/150 | 0 | 61 |
| lite | Qwen3.5-4B | L3 generalized r0016 + targeted retries | all_test_cumulative_extra_budget | 75/150 | 0 | 75 |
| lite | Qwen3.5-4B | L3 self-experience r0016 | all_test_single_run | 58/150 | 1 | 58 |
| lite | Qwen3.5-4B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 76/150 | 1 | 76 |
| verified | Qwen3.5-4B | L1-AgentTracer (initial grading) | baseline_failure_subset | 2/28 | 0 | 24 |
| verified | Qwen3.5-4B | L1-AgentTracer (protected final selection) | baseline_failure_subset | 6/28 | 0 | 28 |
| verified | Qwen3.5-4B | L1-LLMJudge (initial grading) | baseline_failure_subset | 3/28 | 0 | 25 |
| verified | Qwen3.5-4B | L1-LLMJudge (protected final selection) | baseline_failure_subset | 6/28 | 0 | 28 |
| verified | Qwen3.5-4B | AdaMAST | baseline_failure_subset | 7/28 | 0 | 29 |
| verified | Qwen3.5-4B | AgentTracer | baseline_failure_subset | 5/28 | 0 | 27 |
| verified | Qwen3.5-4B | LLM-as-Judge | baseline_failure_subset | 5/28 | 0 | 27 |
| verified | Qwen3.5-4B | L3 generalized r0016 | all_test_single_run | 24/50 | 0 | 24 |
| verified | Qwen3.5-4B | L3 self-experience r0016 | all_test_single_run | 19/50 | 1 | 19 |
| verified | Qwen3.5-4B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 24/50 | 1 | 24 |
| lite | Qwen3.5-9B | AdaMAST (Oct 9 + Oct 14 retry) | baseline_failure_subset | 7/90 | 15 | 67 |
| lite | Qwen3.5-9B | L1-AgentTracer (pre-v3 full90) | baseline_failure_subset | 13/90 | 0 | 73 |
| lite | Qwen3.5-9B | L1-AgentTracer (v5 pure-success subset) | pure_success_retention_subset | 18/23 | 0 | — |
| lite | Qwen3.5-9B | AgentTracer | baseline_failure_subset | 23/90 | 0 | 83 |
| lite | Qwen3.5-9B | LLM-as-Judge | baseline_failure_subset | 16/90 | 0 | 76 |
| lite | Qwen3.5-9B | AdaMAST | baseline_failure_subset | 9/90 | 0 | 69 |
| lite | Qwen3.5-9B | L1-AgentTracer | baseline_failure_subset | 12/90 | 0 | 72 |
| lite | Qwen3.5-9B | L1-LLMJudge | baseline_failure_subset | 20/90 | 0 | 80 |
| lite | Qwen3.5-9B | L3 generalized r0016 | all_test_single_run | 66/150 | 0 | 66 |
| lite | Qwen3.5-9B | L3 self-experience r0016 | all_test_single_run | 55/150 | 0 | 55 |
| lite | Qwen3.5-9B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 66/150 | 0 | 66 |
| verified | Qwen3.5-9B | L1-LLMJudge (direct harness) | baseline_failure_subset | 4/34 | 1 | 20 |
| verified | Qwen3.5-9B | L1-LLMJudge (same-patch audit) | baseline_failure_subset | 4/34 | 0 | 20 |
| verified | Qwen3.5-9B | AgentTracer (closed) | baseline_failure_subset | 4/34 | 0 | 20 |
| verified | Qwen3.5-9B | LLM-as-Judge (closed) | baseline_failure_subset | 4/34 | 0 | 20 |
| verified | Qwen3.5-9B | AdaMAST | baseline_failure_subset | 5/34 | 1 | 21 |
| verified | Qwen3.5-9B | AgentTracer | baseline_failure_subset | 3/34 | 19 | 19 |
| verified | Qwen3.5-9B | LLM-as-Judge | baseline_failure_subset | 0/34 | 27 | 16 |
| verified | Qwen3.5-9B | L1-LLMJudge (blind fallback) | baseline_failure_subset | 4/34 | 1 | 20 |
| verified | Qwen3.5-9B | L3 generalized r0016 | all_test_single_run | 20/50 | 0 | 20 |
| verified | Qwen3.5-9B | L3 self-experience r0016 | all_test_single_run | 20/50 | 1 | 20 |
| verified | Qwen3.5-9B | L3 self-experience r0016 + targeted retries | all_test_cumulative_extra_budget | 22/50 | 1 | 22 |

表内 `official_resolved=0` 且 `other_or_missing=target` 表示无可用二元评估覆盖。失败子集完全无覆盖时，合并列只反映冻结 baseline 的已确认下界。
