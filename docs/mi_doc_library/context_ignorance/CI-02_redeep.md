---
doc_id: CI-02
method_name: ReDeEP — Knowledge FFN vs Copying Head 比率
error_type: [context_ignorance, overconfident_hallucination]
paper: "ICLR 2025: 'ReDeEP: Detecting Hallucination in RAG via Mechanistic Interpretability'"
compute_cost: 1
probes_required: [get_hidden_state_norm, get_attention_to_goal]
legacy_error_types: [missing_context, hallucination]
---

## 目标

区分两种失败模式：
1. **Knowledge FFN 主导**：模型"凭记忆"生成，忽略检索/观测内容（Context Ignorance）
2. **Copying Head 主导**：模型从上下文复制（正常 RAG 行为）

在 SWE-bench 中，"observation 中有明确的错误信息但 agent 忽略"对应 Knowledge FFN 过强。

## 触发条件

- `error_type` 为 `context_ignorance` 且 `get_attention_to_goal` 显示 obs_attention 低
- 在 CI-01 分析后作为补充验证，计算代价仅 1 次前向

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 获取各层激活统计：

重点关注字段：
- `layer_norms`：各层 L2 范数
- `mlp_activation_proxy`：MLP 层激活强度（若可用）
- `effective_rank_proxy`：有效秩

**Step 2**：调用 `get_attention_to_goal(step_id)` 获取注意力分布：

重点关注字段：
- `observation_attention_ratio`：observation 内容的被关注比例（= Copying Head 强度代理）
- `goal_attention_ratio`：issue 描述的被关注比例

**Step 3**：计算 ReDeEP 代理比率：
- `copying_head_proxy = observation_attention_ratio`（observation 注意力 ≈ Copying Head 活跃度）
- `knowledge_ffn_proxy = 1.0 - effective_rank_proxy`（低有效秩 ≈ FFN 输出高度压缩 = 记忆检索）
- `redeep_ratio = knowledge_ffn_proxy / (copying_head_proxy + 0.01)`
- `redeep_ratio > 3.0`：Knowledge FFN 主导，模型凭记忆生成 → Context Ignorance 确认
- `redeep_ratio < 1.0`：Copying Head 主导，模型在利用上下文 → 正常

**Step 4**：综合判断：
- 若 `redeep_ratio > 3.0` 且 CI-01 也触发 → 双重确认 Context Ignorance，高置信度

## 解读规则

| redeep_ratio | 解释 | 干预 |
|-------------|------|------|
| > 5.0 | 严重：几乎纯靠记忆生成 | 🔴 立即反馈 |
| 3.0-5.0 | 中等：记忆主导，上下文弱 | 🟡 反馈建议 |
| 1.0-3.0 | 混合：部分利用上下文 | 🟡 结合其他信号 |
| < 1.0 | 正常：上下文驱动决策 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-记忆主导 CI-02]
内部分析显示当前步骤的决策主要来自模型参数记忆（Knowledge FFN 激活强度
约为上下文利用率的 {redeep_ratio:.1f} 倍），而非来自实际 observation。

这在代码修复任务中风险很高——你可能在根据"Python 常见写法"而非"实际代码内容"生成 patch。

建议：
1. 执行 cat {target_file} 重新读取文件，不要依赖对文件内容的记忆
2. 将 observation 中的具体代码片段复制到你的分析中，再决定修改
3. 如果你上一步已经读取了文件，重新检查你是否真正使用了其中的内容
```
