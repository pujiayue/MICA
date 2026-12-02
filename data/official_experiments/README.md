# 正式实验数据与表格

[TABLES.md](TABLES.md) 的六张正式表由 [cases.csv](cases.csv) 生成。每行 case 由 `run_id + instance_id` 唯一标识。`run_id` 对应正式表中的结果，也可用来定位 [tables.csv](tables.csv) 中的机器可读统计和 [runs.json](runs.json) 中的批次身份。

| 文件 | 内容 |
| --- | --- |
| [cases.csv](cases.csv) | 冻结测试集的逐例 baseline、方法结果、计入正式表的结果及原始日志引用 |
| [tables.csv](tables.csv) | 从逐例数据复算的目标数、通过数、分母、恢复数和覆盖数 |
| [TABLES.md](TABLES.md) | 六张正式表 |
| [runs.json](runs.json) | 各结果的运行身份、归档口径与论文初稿参考值 |
| [sources.csv](sources.csv) | 本次用到的原始文件的归档相对路径、大小和 SHA-256 |

在恢复子集中，仅继承冻结 baseline 已验证通过的任务。没有二元结果的任务仍属于冻结分母，按原记录保留 `eval_error`、`invalid_patch`、`not_evaluable`、`excluded_no_trajectory`、`conflicting_status` 或 `missing_record`。表中的 Evaluation records 是所选方法中有通过、未通过、评估错误或补丁错误记录的 case 数。Without binary result 是最终结果中缺少二元判定的 case 数。两列可以同时计入一个有评估错误的 case。

原始数据来自 138 上的正式批次、英博云直连和英博云迁移副本。英博云原件与 138 副本的 SHA-256 相同时，两条路径均可引用。147 可访问的项目目录未定位到对应批次。HybridGym 在这些位置未找到可绑定到参考表的逐例证据，因此保留在 [论文输入快照](../../reproducibility/paper/mica_experiment_tables_corrected.md) 中，正式表覆盖 SWE-bench Lite 和 Verified。

论文输入快照保留原值。已找到不同口径或不同原始数值的项目，正式表按本目录的逐例记录生成，原始差异可查 [九项复核](../../reproducibility/FINAL_NINE_AUDIT.md)。例如 Qwen3.5-9B Lite L1-AT 使用可复核的 v3 整批，85/150 对应的批次仍待定位。

从仓库根目录复算表格并核对冻结名单、重复行、分母、结果汇总和来源索引。

```bash
python reproducibility/tools/official_case_tables.py
```

使用本地原始归档重新生成本目录。

```bash
python reproducibility/tools/official_case_tables.py --archive /path/to/final_logs
```
