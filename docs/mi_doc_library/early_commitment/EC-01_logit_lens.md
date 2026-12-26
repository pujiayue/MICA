---
doc_id: EC-01
method_name: Logit Lens（逐层解码）
error_type: [early_commitment, overconfident_hallucination]
paper: "nostalgebraist 2020 blog; Belrose et al. ICML 2023 (Tuned Lens)"
compute_cost: 1
probes_required: [get_logits_entropy, get_hidden_state_norm]
legacy_error_types: [hallucination, wrong_tool_call]
---

## 目标

检测 Act Agent 是否在早层（< n_layers/3）就锁定了错误的输出方向。若模型在极早阶段就已确定
动作方向，后续层的计算无法纠正，会导致输出 patch 虽然置信度高但方向错误（Early Commitment）。

## 触发条件

满足以下任一条件时激活本方法：
- `error_type` 为 `early_commitment` 或 `overconfident_hallucination`
- `get_logits_entropy` 返回 `tvc_pattern = "locked"`（top-1 prob > 0.9，entropy < 0.5）
- TracerV2 定位原因包含"过早提交"、"early"、"locked"、"committed"

## 分析步骤

**Step 1**：调用 `get_logits_entropy(step_id)` 获取 logits 分布指标：
```
重点关注字段：
- top1_prob：最终 top-1 token 的概率
- entropy：logits 熵（越低 = 越确定）
- tvc_pattern：locked / focused / scattered / uniform
```

**Step 2**：调用 `get_hidden_state_norm(step_id)` 获取各层 hidden state 统计：
```
重点关注字段：
- layer_norms：各层 L2 范数列表（长度 = n_layers）
- norm_variance：层间范数方差（越低 = 表示越均匀/退化）
- effective_rank_proxy：有效秩代理（low = 表示压缩）
```

**Step 3**：推断 commitment_layer（Early Commitment 层）：
- 若 `layer_norms` 的标准差在前 1/3 层内急剧下降（下降 > 均值的 30%），判定为早层固化
- 若 `entropy < 0.5` 且 `top1_prob > 0.85`，结合 `norm_variance < 0.1`，确认 Early Commitment

**Step 4**：判断固化方向是否正确：
- 对比 top-1 token 与任务期望动作（来自 TracerV2 的 `expected_action`）
- 若两者不一致 = **Early Commitment + Wrong Direction**（高危信号）

## 解读规则

| 指标组合 | 解释 | 干预级别 |
|---------|------|---------|
| `locked` + norm_variance < 0.05 | 极度早期固化，深层无效计算 | 🔴 立即反馈 |
| `locked` + norm_variance 0.05-0.15 | 中等固化，后续层轻微修正 | 🟡 反馈建议 |
| `focused` + entropy 0.5-1.5 | 正常深层锁定，可接受 | 🟢 记录即可 |
| `scattered` / `uniform` | 模型不确定，可能随机探索 | 🟡 结合其他探针 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-早期固化 EC-01]
当前步骤的决策在极早阶段（前1/3层）已固化，logits熵={entropy:.2f}（正常值>1.5），
top-1置信度={top1_prob:.1%}（异常高）。

这意味着模型未充分利用observation中的上下文信息做出本次决策。

建议：
1. 重新仔细阅读最近一次observation（特别是错误信息的第一行）
2. 不要重复执行 {last_action_type} 操作
3. 先执行 `git diff HEAD` 确认当前已修改的内容，再决定下一步
4. 如果patch方向有误，执行 `git checkout -- {file}` 回滚后重新分析
```
