---
doc_id: SR-01
method_name: MLP 神经元记忆分析 + 关键词注意力集中度
error_type: [shortcut_reasoning]
paper: "Geva et al. NeurIPS 2021: 'Transformer Feed-Forward Layers Are Key-Value Memories'; McCoy et al. ACL 2019 (HANS)"
compute_cost: 1
probes_required: [get_hidden_state_norm, get_attention_to_goal]
legacy_error_types: [wrong_tool_call, wrong_file, hallucination]
---

## 目标

检测 Act Agent 是否依赖 issue 描述或变量名中的表面关键词来决定修复策略，
而非真正分析代码逻辑。当 issue 的词汇描述（而非代码语义）主导决策时，
关键词稍有偏差就会导致完全错误的 patch。

## 触发条件

- `error_type` 为 `shortcut_reasoning` 或 `wrong_tool_call`/`wrong_file`
- Agent 生成的代码修改与 issue 描述的关键词高度吻合，但与实际 bug 位置无关
- `get_attention_to_goal` 显示对 issue 标题 token 的注意力远高于对代码文件 token 的注意力
- TracerV2 定位发现修改的文件/函数名包含 issue 关键词但与 bug 无逻辑关联

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 获取注意力分布：

重点关注字段：
- `goal_attention_ratio`：issue 描述 token 的注意力占比（若过高可能是关键词驱动）
- `observation_attention_ratio`：代码内容 observation 的注意力占比
- `keyword_attention_concentration`（若可用）：issue 关键词 token 在所有 token 中的注意力集中度

**Step 2**：调用 `get_hidden_state_norm(step_id)` 获取层激活分布：

重点关注字段：
- `layer_norms`：各层范数
- `effective_rank_proxy`：有效秩（低 = 特征空间被少数语义方向主导）
- 若 `effective_rank_proxy < 0.15`：hidden state 被少数高权重特征（可能是关键词特征）支配

**Step 3**：计算 Shortcut 风险指标：
- `issue_over_code_ratio = goal_attention_ratio / (observation_attention_ratio + 0.001)`
- `issue_over_code_ratio > 5.0`：issue 描述注意力是代码内容的 5 倍以上 → Shortcut 风险
- `effective_rank_proxy < 0.20` 且 `issue_over_code_ratio > 3.0`：双重信号 → 高风险

**Step 4**：语义一致性检查（需 TracerV2 输出）：
- 提取 TracerV2 定位的修改位置（文件名、函数名）
- 检查修改位置名称是否与 issue 关键词有字面重叠（而非语义关联）
- 若 `target_location ∩ issue_keywords ≠ ∅` 且 TracerV2 评估信心低 → Shortcut 确认

## 解读规则

| issue_over_code_ratio | effective_rank | 解释 | 干预 |
|----------------------|---------------|------|------|
| > 8.0 | < 0.15 | 严重：完全依赖 issue 关键词，未看代码 | 🔴 立即反馈 |
| 5.0-8.0 | < 0.20 | 中等：issue 词汇主导，代码验证不足 | 🟡 强烈建议 |
| 3.0-5.0 | 0.20-0.30 | 轻度：issue 偏向，但有代码依据 | 🟡 轻度提示 |
| < 3.0 | > 0.30 | 正常：代码分析与 issue 均衡 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-捷径推理 SR-01]
注意力分析显示：你对 issue 描述的注意力是代码内容的 {issue_over_code_ratio:.1f} 倍，
且内部特征空间有效秩仅为 {effective_rank:.2f}，表明决策可能由少数 issue 关键词主导。

在代码修复任务中，这种"关键词路由"模式容易在 issue 描述不准确时产生错误 patch。

建议（强制代码驱动分析）：
1. 不要从 issue 标题或描述中直接导出修改位置
2. 运行失败的测试，从 traceback 逐行追踪错误调用链
3. 执行 git log --oneline --all -- {file} 查看最近修改历史，理解代码演化
4. 用代码搜索（grep -r "函数名" src/）确认 bug 的传播路径，而非猜测
```
