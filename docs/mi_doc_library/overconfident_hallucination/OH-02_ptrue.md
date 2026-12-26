---
doc_id: OH-02
method_name: P(True) 自我校准
error_type: [overconfident_hallucination]
paper: "Kadavath et al. arXiv 2022: 'Language Models (Mostly) Know What They Know'"
compute_cost: 2
probes_required: [get_logits_entropy]
legacy_error_types: [hallucination]
---

## 目标

通过追加"这个动作是否正确"的自评提示，提取模型对自身输出的内部置信度。
当 `P(True)` 低但 `top1_prob` 高时，说明模型"嘴上说不知道，但已经输出了高置信度的错误内容"
——即 Overconfident Hallucination 的内外不一致证据。

作为 OH-01（TVC）的补充验证，提供更语义化的自我校准信号。

## 触发条件

- OH-01 已触发（`tvc_pattern = "locked"`）且需要更高置信度的诊断
- `error_type` 为 `overconfident_hallucination`
- 在不可逆操作（`edit_file`、`execute_bash` with file modification）之前调用

## 分析步骤

**Step 1**（已有 OH-01 结果，直接使用）：
- 从 OH-01 获取 `top1_prob` 和 `entropy` 基准值

**Step 2**：构造 P(True) 自评提示并调用 `get_logits_entropy`：
- 在当前 action 文本后追加：`\n\n以上操作能成功修复这个 bug 吗？（是/否）：`
- 调用 `get_logits_entropy(step_id, suffix="...以上操作能成功...是/否：")`
- 从 logits 中提取 P("是") vs P("否")：
  - 若 token "是" 的概率 > 0.7：P(True) 高，模型自评乐观
  - 若 token "是" 的概率 < 0.4：P(True) 低，模型内部存疑

**Step 3**：计算不一致性：
- `inconsistency = top1_prob（原始）- p_true（自评）`
- `inconsistency > 0.5`：内外极度不一致 → 强烈 Overconfident Hallucination 信号
- `inconsistency < 0.1`：内外一致（两者都高或都低）→ 正常

**Step 4**：综合判断：
- `top1_prob > 0.90` AND `p_true < 0.40`：模型以高置信度输出但内部认为不对 → 🔴
- `top1_prob > 0.90` AND `p_true > 0.70`：高置信且自评乐观 → 可能正确，但仍需验证
- `top1_prob < 0.70` AND `p_true < 0.40`：低置信且自评消极 → 模型不确定

## 解读规则

| top1_prob（原始） | p_true（自评） | inconsistency | 解释 | 干预 |
|-----------------|--------------|--------------|------|------|
| > 0.90 | < 0.40 | > 0.50 | 内外极度不一致，强幻觉信号 | 🔴 立即反馈 |
| > 0.90 | 0.40-0.70 | 0.20-0.50 | 自评不确定，需要验证 | 🟡 建议核查 |
| > 0.90 | > 0.70 | < 0.20 | 内外一致，可能正确 | 🟡 仍建议验证 |
| < 0.70 | < 0.40 | 任意 | 模型不确定，应谨慎 | 🟡 轻度提示 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-自我校准 OH-02]
自我校准分析：你的输出置信度为 {top1_prob:.1%}，但内部自评"此操作能修复 bug"的
概率仅为 {p_true:.1%}（不一致度={inconsistency:.2f}）。

这是模型内部"知道有问题但仍输出"的典型模式。

建议：
1. 在执行当前操作前，先用小步骤验证你的假设
2. 如果要修改 {file}，先执行 python -c "import {module}; print({module}.{function}.__doc__)"
   确认函数签名
3. 将你的修改计划分解为：先读→验证→再改，而非直接 str_replace
```
