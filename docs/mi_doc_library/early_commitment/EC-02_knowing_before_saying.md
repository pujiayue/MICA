---
doc_id: EC-02
method_name: Knowing Before Saying（生成前成功预测）
error_type: [early_commitment]
paper: "ACL 2025 Findings: 'Knowing Before Saying: Predicting CoT Success from Initial Representations'"
compute_cost: 1
probes_required: [get_hidden_state_norm]
legacy_error_types: [hallucination, incomplete_plan]
---

## 目标

在 Act Agent 开始生成动作之前，通过输入末尾的 hidden state 预测该步骤是否会成功。
论文发现：CoT 推理的成功/失败在生成前就已编码于最后 1/4 层的 hidden state 中（准确率 60-76%）。
这为 MIRCA Critical Agent 提供了"预判失败"而非"事后分析"的能力。

## 触发条件

- 在 Act Agent 生成动作之前调用（proactive 模式）
- `error_type` 为 `early_commitment`
- `get_hidden_state_norm` 的 `effective_rank_proxy` 值极低（< 0.15）

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 获取输入处理后（生成前）的 hidden state 统计：

重点关注字段：
- `layer_norms[-8:]`：最后 8 层的范数（对应"语义信息最丰富层段"）
- `effective_rank_proxy`：有效秩代理值
- `norm_variance`：层间范数方差

**Step 2**：提取"成功预测"特征向量（无监督变体）：
- 计算最后 8 层范数的均值 `mean_last8`
- 计算最后 8 层范数相对全层均值的比例 `ratio = mean_last8 / mean_all_layers`
- `ratio > 1.5`：最后几层激活较强 = 模型有充分的"表示准备" → 成功概率较高
- `ratio < 0.8`：最后几层激活偏弱 = 表示未充分形成 → 失败风险高

**Step 3**：结合 `norm_variance` 判断：
- `norm_variance > 0.3` + `ratio > 1.5`：层间丰富差异，正常深层加工 → 正常
- `norm_variance < 0.1` + `ratio < 0.8`：呈退化状态，各层几乎相同 → 高失败风险

## 解读规则

| ratio | norm_variance | 解释 | 预测 |
|-------|--------------|------|------|
| > 1.5 | > 0.3 | 正常深层加工，表示充分 | 🟢 成功概率高 |
| 1.0-1.5 | 0.1-0.3 | 中等加工深度 | 🟡 中等风险 |
| < 0.8 | < 0.1 | 表示未充分形成，退化 | 🔴 高失败风险 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-生成前预测 EC-02]
根据当前步骤输入的内部表示分析，hidden state 特征（最后层激活比={ratio:.2f}，
层间方差={norm_variance:.3f}）显示本步骤存在较高失败风险。

建议在生成动作前：
1. 确认你已完整阅读最近的 observation（滚动到末尾）
2. 明确说明"根据 observation 第X行的{具体错误信息}"来解释你的动作决策
3. 如果不确定文件状态，先执行 cat {file} | head -50 重新确认
```
