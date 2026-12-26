---
doc_id: OH-01
method_name: TVC（Top-k Vocab Concentration，词汇集中度）
error_type: [overconfident_hallucination]
paper: "MIRCA 内部实现基于 ICLR 2025 arXiv:2401.08044; Kadavath et al. arXiv 2022"
compute_cost: 1
probes_required: [get_logits_entropy]
legacy_error_types: [hallucination, wrong_tool_call]
---

## 目标

检测 Act Agent 以"极高置信度"生成错误内容——即模型内部没有不确定性信号，
直接以接近 1.0 的概率输出错误动作（Overconfident Hallucination）。
这是最难从输出层面发现的失败类型：输出语法正确、语义自洽，但结果是错的。

## 触发条件

- `error_type` 为 `overconfident_hallucination` 或 `hallucination`
- `get_logits_entropy` 返回 `tvc_pattern = "locked"` 或 `top1_prob > 0.90`
- 生成了 `str_replace` 或 `create_file` 等不可逆操作时优先检查

## 分析步骤

**Step 1**：调用 `get_logits_entropy(step_id)` 获取完整 logits 分布：

重点关注字段：
- `top1_prob`：最终 top-1 token 概率（核心指标）
- `top3_prob`：top-3 累积概率
- `top10_prob`：top-10 累积概率
- `entropy`：logits 熵（越低 = 越确定）
- `tvc_pattern`：locked（极度集中）/ focused（适度集中）/ scattered（分散）/ uniform（均匀）

**Step 2**：TVC 分析——判断集中度是否异常：

计算集中度指标：
- `concentration_ratio = top1_prob / (top10_prob / 10 + 0.001)`
  - 均匀分布时 concentration_ratio = 1.0
  - locked 状态时 concentration_ratio >> 5.0
- `top1_top2_gap = top1_prob - top2_prob`（若可用）：gap > 0.5 = 决策高度固化

**Step 3**：判断是否为"有害过度自信"（区分正常高置信 vs 幻觉高置信）：
- 生成常规 shell 命令（cd、ls、cat）时高置信是正常的
- 生成具体代码路径（文件名、函数名、行号、参数）时高置信需要警惕
- 若 `tvc_pattern = "locked"` 且当前生成的是文件路径或函数名 → 高危

**Step 4**：综合置信度异常程度：
- `locked` (top1 > 0.90, entropy < 0.5)：过度自信，强烈怀疑幻觉
- `focused` (top1 0.70-0.90, entropy 0.5-1.5)：自信但在合理范围
- `scattered` (top1 < 0.50, entropy > 2.0)：不确定，可能在随机探索
- `uniform` (entropy > 3.0)：退化/随机，需要 RC-01 进一步分析

## 解读规则

| tvc_pattern | top1_prob | entropy | 生成内容类型 | 干预 |
|-------------|----------|---------|------------|------|
| locked | > 0.90 | < 0.50 | 文件名/函数名/行号 | 🔴 立即验证 |
| locked | > 0.90 | < 0.50 | Shell 命令 | 🟡 轻度提示 |
| focused | 0.70-0.90 | 0.5-1.5 | 任意 | 🟢 正常 |
| scattered | < 0.50 | > 2.0 | 任意 | 🟡 不确定性高 |
| uniform | < 0.20 | > 3.0 | 任意 | 🔴 退化状态 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-过度自信 OH-01]
内部 logits 分析显示当前步骤的 top-1 token 概率为 {top1_prob:.1%}（正常值 60-85%），
entropy={entropy:.2f}（正常值 0.8-2.5），模式为 "{tvc_pattern}"。

这种极度确定性在生成 {content_type} 时需要警惕——模型可能凭先验确信了一个错误答案。

建议：
1. 在执行 str_replace 或文件修改前，先用 grep 命令验证你要修改的代码片段确实存在
2. 执行 grep -n "{target_snippet}" {file} 确认目标代码的精确内容
3. 如果 grep 找不到你预期的内容，说明你的记忆有误，需要重新 cat 文件
```
