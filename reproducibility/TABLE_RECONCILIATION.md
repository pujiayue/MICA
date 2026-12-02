# 论文更正表与历史证据核对

论文表采用用户提供的 Markdown 原件。六张表的 CSV 与 JSON 从原件抽取，保留每个单元格的值、百分比精度、空白、破折号和顺序。另两张核对表提供从论文单元格到历史证据的映射，保存实测汇总、样本覆盖、运行身份和来源路径。九项差异的最终复核见专文。[九项差异复核](FINAL_NINE_AUDIT.md) · [论文表原件](paper/mica_experiment_tables_corrected.md) · [六张结构化表](paper/tables/tables.json) · [主表证据](results/corrected_table1_evidence.csv) · [表 2–6 证据](results/corrected_tables2_to_6_evidence.csv)

## 第二轮找到的证据

| 模型与范围 | 核验 | 来源记录 |
| --- | --- | --- |
| Qwen3.6 Lite L1-AT、L1-J | 两组各有 64/64 条最终官方二元记录。分别恢复 19 和 20 例，合并 86 个基线通过后为 105/150、106/150 | 英博云迁移归档的 data1 补全批次，逐例与 64 个冻结 ID 完整相等 |
| Qwen3.6 Lite 纯 AT、Judge | 逐例找到 15 和 11 个恢复，合并为 101/150、97/150。AT 有 62 条、Judge 有 64 条二元记录 | 纯方法独立恢复评估 |
| Qwen3.6 Verified 纯 AT、Judge | 各组 23/23 条官方记录，各恢复 3 例，合并均为 30/50 | 纯方法恢复评估及对应合并账本 |
| Qwen3.6 Verified L1-AT、L1-J | 各 23 个逐例终态。按该批内置验证口径分别恢复 4 和 5 例，合并 31/50、32/50 | 9 月 17 日完结清单和逐例结果。空指导修复后另一次运行是 31/50、31/50，分别保留 |
| Qwen3.5-9B Verified 纯 AT、Judge | 原始与补全记录互斥，合并后各 34/34 条官方二元记录、各恢复 4 例，测试集各 20/50 | 9 月 9 日原始批次和 9 月 17 日补全批次 |
| Qwen3.5-9B Verified L1-AT | 34/34 个终态，按内置验证口径恢复 6 例，合并 22/50 | 逐例 complete.json 与矩阵终态 |
| GPTOSS Verified 纯 AT 和 L1-AT | 33 例历史全轮复核的纯 AT 恢复 4 例。L1-AT 修复验证器后的 33 个终态中恢复 6 例。合并分别为 21/50、23/50 | 9 月 16 日复核及新 L1 重跑 |
| GPTOSS Lite 累计消融与步数敏感性 | 完整组 AT 的 31/106、Judge 的 26/106 分别绑定各自补跑来源。表 4 的九项累计可由原始结果、补跑与同预算 baseline 继承集合复算 | 10 月 14 日补跑合并记录、11 月 26 日有序补跑完结记录 |
| Qwen3.5-4B Lite L3 共享经验 | 150 个逐例合并记录中 75 例通过，与更正表 50.00% 一致。早期单次运行的 61/150 独立保留 | 10 月 4 日官方结果去重合并，属于定向补跑累计 |

新增逐例归档来自 138 的实验目录和其所保存的英博云迁移副本。147 已连接，所检查的可访问项目目录没有发现可以绑定这批公式和冻结划分的原始文件。表 1 的 HybridGym 保留为用户表格参考值。Qwen3.6 Lite AdaMAST 原表为空，历史运行留在独立台账。

## 分母、筛选和来源字段

- 测试分母是冻结 Lite test150 和 Verified test50。全量基线库存另有 Lite 300 和 Verified 500。差异按模型、方法、冻结分割、版次、预算及官方批次保留。
- 失败子集恢复汇总继承同口径 baseline 的已通过任务。L3 全测试集汇总按冻结队列计数。本表的 L3 (1) 为自我经验，L3 (2) 为共享经验；历史定向重试单列。
- 非二元、官方评估失败、空补丁、未提交、来源不一致和冻结名单之外的任务在逐例台账中保留。它们的证据标签能区分生成终态、内置 testspec 判定、历史复核和独立 CPU 官方结果。
- `matching_case_count` 表示逐例日志聚合匹配且目标分母覆盖完整。`matching_count_with_nonbinary` 表示通过数一致，仍有非二元或未观测结果。`matching_terminal_selection`、`runner_terminal` 和 `matching_full_regrade` 指不同类型的内置验证或复核证据。
- `distinct_archived_run` 和 `partial_evidence` 给出可重建的历史结果及来源。`distinct_count_same_patch_audited` 指 Qwen3.5-9B Verified L1-J 用补丁哈希核对后确认合并 20/50，论文参考值为 21/50。`distinct_threshold_and_retry_budget` 指 GPTOSS Lite 阈值 0.20 的 AT 累计 23/106，论文参考值 31/106 对应 0.28 的追加重试。`historical_denominator_mismatch` 指 Qwen3.5-4B Lite 的五列恢复方法，采用 74 个冻结 baseline 通过时比表 1 各少 1 例。原始等预算消融及后续累计补跑分别保存。
- 表 2 和表 3 是 106 个冻结 baseline 失败任务上的恢复，表 4 是每档重新执行 150 个完整任务后的条件流程累计。表 2 的 300/400 步引用敏感性批次；500 步和表 3 的复用 k=3 按更正表绑定到完整组累计条件。表 3 的评估记录列保存原表口径。

逐例行、原始文档及快照均通过发布目录的来源索引查找。原始档案集中于发布目录旁的 `final_logs/`，使用该目录下的 `SHA256SUMS.csv` 核查文件。[逐例官方台账](results/benchmark_case_outcomes.csv) · [新寻回终态](results/source_closure_cases.csv) · [归档和复算入口](README.md)
