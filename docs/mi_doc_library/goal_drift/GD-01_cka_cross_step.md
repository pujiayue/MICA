---
doc_id: GD-01
method_name: 步间 CKA 表示漂移分析
error_type: [goal_drift]
paper: "Kornblith et al. ICML 2019 (CKA); Langosco et al. ICML 2022 (Goal Misgeneralization)"
compute_cost: 2
probes_required: [get_hidden_state_norm, get_attention_to_goal]
legacy_error_types: [incomplete_plan, early_termination, wrong_file]
---

## 目标

检测 Act Agent 随着轨迹推进，对原始任务目标的内部表示是否发生漂移。
Goal Drift 的外在表现：agent 每步动作都"看起来合理"，但整体轨迹偏离了原始 issue 的要求。
内在机制：goal token（issue 描述）在 hidden state 中的信息量随步骤递减，被近期操作信息覆盖。

## 触发条件

- `error_type` 为 `goal_drift`、`incomplete_plan` 或 `early_termination`
- 当前步骤 > 10 步（早期步骤漂移不显著）
- `get_attention_to_goal` 返回 `goal_attention_ratio` 相对步骤 1 下降 > 50%
- TracerV2 定位原因包含"偏离"、"drift"、"目标"、"original issue"

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 获取目标注意力：

重点关注字段：
- `goal_attention_ratio`：当前步骤对 issue 描述 token 的注意力比例
- `recent_obs_attention_ratio`：对最近 3 条 observation 的注意力比例
- `attention_trend`：若包含历史值，提取趋势方向

**Step 2**：调用 `get_hidden_state_norm(step_id)` 获取当前表示状态：

重点关注字段：
- `layer_norms`：各层范数（用于估计表示"能量"分布）
- `norm_variance`：层间方差（低方差 = 表示趋同/退化）
- `effective_rank_proxy`：有效秩代理

**Step 3**：计算漂移程度（跨步比较，若历史数据可用）：
- `drift_score = 1.0 - goal_attention_ratio / baseline_goal_attention`
  - `baseline_goal_attention`：步骤 1-3 的平均 goal_attention_ratio（从历史 probe 结果获取）
- `drift_score > 0.5`：目标注意力下降超过 50% → Goal Drift 确认
- `drift_score > 0.8`：目标注意力下降超过 80% → 严重 Goal Drift

**Step 4**（无历史数据时）：
- `goal_attention_ratio < 0.02` 绝对阈值 → 无论历史如何，当前目标信息极弱
- `recent_obs_attention_ratio > 5 * goal_attention_ratio`：近期操作完全主导 → Goal Drift

## 解读规则

| goal_attn | recent_obs_attn / goal_attn | 解释 | 干预 |
|-----------|---------------------------|------|------|
| < 0.01 | > 10x | 目标信息完全丢失 | 🔴 立即反馈 |
| 0.01-0.05 | 5-10x | 目标信息严重稀释 | 🟡 强烈建议 |
| 0.05-0.10 | 2-5x | 轻度漂移，可接受 | 🟡 轻度提示 |
| > 0.10 | < 2x | 目标持续清晰 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-目标漂移 GD-01]
当前步骤对原始 issue 描述的注意力权重仅为 {goal_attention_ratio:.2%}，
而对最近操作的注意力为 {recent_obs_attention_ratio:.2%}（高出约 {ratio:.0f} 倍）。

这表明你的决策已从"解决原始 issue"转向"应对最近的错误信息"，存在目标漂移风险。

建议：
1. 重新阅读 issue 的原始描述，特别是其中的"期望行为"部分
2. 问自己：当前这一步操作，直接服务于 issue 要求的哪个目标？
3. 如果正在修复测试失败，确认该测试直接对应 issue 描述的行为，而非间接测试
4. 执行 git log --oneline -5 确认你最近的修改是否与原始 issue 对齐
```
