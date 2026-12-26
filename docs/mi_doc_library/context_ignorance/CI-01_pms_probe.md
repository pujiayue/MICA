---
doc_id: CI-01
method_name: PMS（Probability Mass Shift，概率质量偏移）
error_type: [context_ignorance]
paper: "ACL 2024 arXiv:2404.01329; MIRCA 内部实现于 hidden_state_probe.py"
compute_cost: 2
probes_required: [get_logits_entropy, get_attention_to_goal]
legacy_error_types: [missing_context, wrong_file]
---

## 目标

检测 Act Agent 是否真正利用了 observation 中的信息，还是忽略上下文、依赖语言先验输出动作。
PMS 度量"全上下文 vs 截断上下文"的决策变化量：变化越小 = 上下文贡献越少 = Context Ignorance。

## 触发条件

满足以下任一条件时激活：
- `error_type` 为 `context_ignorance` 或 `missing_context`
- `get_attention_to_goal` 返回 `goal_attention_ratio < 0.05`（目标 token 注意力极低）
- TracerV2 定位原因包含"忽略"、"没有读取"、"context not used"、"ignored"

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 获取目标注意力分析：

重点关注字段：
- `goal_attention_ratio`：issue 描述 token 的平均注意力权重占比
- `observation_attention_ratio`：最近 observation 的平均注意力权重占比
- `sink_token_ratio`：sink token（BOS/特殊 token）占总注意力的比例

**Step 2**：调用 `get_logits_entropy(step_id)` 获取决策置信度：

重点关注字段：
- `top1_prob`：最终 top-1 token 概率
- `tvc_pattern`：locked / focused / scattered
- `context_sensitivity`（若可用）：全上下文 vs 截断上下文的 top-1 概率差

**Step 3**：PMS 计算（若 `context_sensitivity` 可用）：
- `pms = abs(top1_prob_full - top1_prob_truncated)`
- `pms < 0.05`：上下文对决策贡献极小 → Context Ignorance 确认
- `pms > 0.20`：上下文有实质贡献 → 正常

**Step 4**（无 context_sensitivity 时的替代判断）：
- `goal_attention_ratio < 0.03` AND `observation_attention_ratio < 0.05`：注意力完全未分配到任务相关 token
- `sink_token_ratio > 0.50`：超过一半注意力在 sink token 上 → 严重 Context Ignorance

## 解读规则

| goal_attn | obs_attn | sink_ratio | 解释 | 干预级别 |
|-----------|----------|-----------|------|---------|
| < 0.03 | < 0.05 | > 0.50 | 注意力完全被 sink 占据，任务信息被忽略 | 🔴 立即反馈 |
| 0.03-0.08 | 0.05-0.15 | 0.30-0.50 | 注意力分配不足，上下文利用率低 | 🟡 反馈建议 |
| > 0.10 | > 0.15 | < 0.30 | 正常注意力分配 | 🟢 记录即可 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-上下文忽略 CI-01]
内部注意力分析显示：当前步骤对 issue 描述的注意力权重仅为 {goal_attention_ratio:.1%}，
对最近 observation 的注意力仅为 {observation_attention_ratio:.1%}，
而 {sink_token_ratio:.1%} 的注意力集中在无语义内容的特殊 token 上。

这意味着当前决策主要来自语言先验，而非实际观测到的内容。

建议：
1. 请重新阅读上一步的 observation，特别是其中的错误信息或文件内容
2. 在你的回复中，先引用 observation 中的具体内容，再说明你的下一步动作
3. 如果 observation 太长，先执行 grep 命令定位关键信息，再做决策
```
