---
doc_id: RC-01
method_name: 有效秩监测 + 步间范数变化
error_type: [representation_collapse]
paper: "Elhage et al. Anthropic 2022 (Toy Models of Superposition); Kornblith et al. ICML 2019 (CKA); Holtzman et al. ICLR 2020 (Neural Text Degeneration)"
compute_cost: 1
probes_required: [get_hidden_state_norm, get_logits_entropy]
legacy_error_types: [repetition_loop, early_termination]
---

## 目标

检测 Act Agent 是否陷入"空转"状态：连续多次相似操作后，hidden state 收敛到低维吸引子，
每步内部表示几乎相同，无法产生新的信息增益。从输出看"在探索"，实际上已退化。

## 触发条件

- `error_type` 为 `representation_collapse` 或 `repetition_loop`
- 当前步骤 > 5 步（需要有历史对比）
- 最近 3 步的动作类型相同（如连续 read_file / run_tests）
- `get_hidden_state_norm` 返回 `norm_variance < 0.08`
- TracerV2 定位原因包含"重复"、"循环"、"repeat"、"loop"、"stuck"

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 获取当前表示状态：

重点关注字段：
- `layer_norms`：各层 L2 范数列表
- `norm_variance`：层间范数方差（核心指标）
- `effective_rank_proxy`：有效秩代理（0-1，越低越退化）
- `norm_mean`：层均值范数

**Step 2**：调用 `get_logits_entropy(step_id)` 获取生成多样性：

重点关注字段：
- `entropy`：logits 熵（低熵 = 决策高度集中，多样性低）
- `tvc_pattern`：locked 表示完全退化
- `top1_prob`：若极高（> 0.95）说明生成已"固化"

**Step 3**：计算退化指数：
- `collapse_score = (1 - effective_rank_proxy) * (1 - norm_variance / 0.3)`
  - `effective_rank_proxy < 0.15` AND `norm_variance < 0.05`：得分接近 1.0 → 严重退化
- 若历史数据可用：`delta_norm_variance = |current_norm_variance - prev_norm_variance|`
  - `delta_norm_variance < 0.02`（连续 3 步）：表示状态已收敛 → 退化确认

**Step 4**：结合 logits 退化：
- `entropy < 0.3` 且 `effective_rank_proxy < 0.2`：双重退化（表示层 + 输出层）→ 最高危险
- 仅表示退化（effective_rank 低）而 entropy 正常：可能只是临时收敛，风险较低

## 解读规则

| effective_rank | norm_variance | entropy | 解释 | 干预 |
|---------------|--------------|---------|------|------|
| < 0.10 | < 0.03 | < 0.3 | 全面退化：表示+输出均收敛 | 🔴 立即反馈 |
| < 0.15 | < 0.05 | 0.3-1.0 | 表示退化，但输出尚可 | 🟡 强烈建议 |
| 0.15-0.30 | 0.05-0.10 | 1.0-2.0 | 轻度退化，开始收敛 | 🟡 轻度提示 |
| > 0.30 | > 0.10 | > 2.0 | 正常，活跃探索 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-表示退化 RC-01]
内部表示分析显示当前步骤的 hidden state 有效秩降至 {effective_rank:.2f}（正常值 > 0.30），
层间方差仅为 {norm_variance:.3f}，显示模型内部计算已陷入低维循环，
新的操作无法产生有效的信息增益。

这通常发生在重复执行相同操作 3 次以上之后。

建议（选择一个完全不同的方向）：
1. 停止重复当前操作类型（{last_action_type}）
2. 切换策略：如果一直在读文件 → 改为搜索；一直在改代码 → 先运行测试诊断
3. 执行 git stash 暂存当前改动，从干净状态重新分析问题
4. 明确说明"基于以下新证据我改变策略"，而非继续之前的方向
```
