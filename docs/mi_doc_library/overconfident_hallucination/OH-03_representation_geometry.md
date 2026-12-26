---
doc_id: OH-03
method_name: 表示几何真实性探测（Linear Representation + Truth Direction）
error_type: [overconfident_hallucination, early_commitment]
paper: "Marks & Tegmark ICLR 2024: 'The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets'; Zou et al. 2023: 'Representation Engineering: A Top-Down Approach to AI Transparency'"
compute_cost: 2
probes_required: [get_hidden_state_norm, get_logits_entropy]
---

## 目标

利用 hidden state 的几何结构检测 Agent 生成内容的"真实性方向"是否对齐。

**Marks & Tegmark (ICLR 2024) 核心发现**：
在 LLM 的 hidden space 中，"真实/虚假"概念在中层（~n_layers/2）以线性方向编码。
可以通过测量 hidden state 在"真实性主方向"上的投影来判断模型是否"知道"自己在生成错误内容。

**Zou et al. 2023 (RepE) 核心发现**：
概念性控制向量（如"确定性"、"正确性"）可以被提取并用来诊断模型的内部状态，
即使输出层表现为高置信度，hidden states 中的"不确定性方向"激活仍可能暴露问题。

**软件工程应用**：
当 Agent 生成 API 调用时，hidden states 中是否编码了"我不确定这个函数存在"的信号？
即使 logits 显示高置信度，中层 hidden state 的范数模式可能揭示内在的不一致性。

## 触发条件

- `error_type` 为 `overconfident_hallucination`
- OH-01 (TVC) 已确认高置信度（`tvc_pattern = "locked"`）
- 需要进一步确认是"真实高置信"还是"虚假高置信"
- 当前步骤涉及生成具体代码（特别是 API/函数调用）

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 获取层范数轮廓：

重点关注字段：
- `layer_norms`：全部层的 L2 范数（长度 = n_layers）
- 计算"中层-尾层不一致性指数"：
  ```
  mid_layers = layer_norms[n//3 : 2*n//3]
  tail_layers = layer_norms[2*n//3:]
  
  MLTI = std(mid_layers) / (mean(tail_layers) + 0.001)
  ```
  - MLTI > 0.3：中层表示高度不稳定，与最终输出不一致 → 内部矛盾信号
  - MLTI < 0.1：中层与尾层一致，表示稳定

- 计算"层间跳跃" (layer jump)：
  ```
  max_jump = max(|layer_norms[i+1] - layer_norms[i]| for i in range(n-1))
  jump_layer = argmax of jumps
  ```
  - 若 `max_jump / mean(layer_norms) > 0.4` 且 `jump_layer` 在中层：
    中层存在突变，可能是不一致信号被抑制的位置

**Step 2**：调用 `get_logits_entropy(step_id)` 获取输出层置信度：

- 对比 `top1_prob`（输出高置信）与 `MLTI`（中层不一致性）：
  - 高 top1_prob + 高 MLTI = **"假性确定"**：输出层高置信但中间表示不稳定
  - 高 top1_prob + 低 MLTI = **"真性确定"**：从中层到输出层一致高置信

**Step 3**：计算表示真实性分 (RTS)：
```
certainty_score = top1_prob × (1 - MLTI)
uncertainty_signal = MLTI × (1 - effective_rank_proxy)

RTS = certainty_score / (uncertainty_signal + 0.1)
```
- RTS > 3.0：高置信且内部一致 → 可信
- RTS 1.0-3.0：中等，有内部不一致信号
- RTS < 1.0：输出置信但内部高度不一致 → 虚假高置信警告

**Step 4**：综合 OH-01 与 OH-03 结论：
- OH-01 检测表面置信度
- OH-03 检测内部一致性
- 两者均异常 → 强烈幻觉信号
- 仅 OH-01 异常 → 需要 OH-03 区分真/假高置信

## 解读规则

| top1_prob | MLTI | RTS | 解释 | 干预 |
|-----------|------|-----|------|------|
| > 0.90 | > 0.3 | < 1.0 | 虚假高置信：输出确定但内部矛盾 | 🔴 高危幻觉 |
| > 0.90 | < 0.1 | > 3.0 | 真实高置信：从中层到输出一致确定 | 🟢 可信 |
| 0.70-0.90 | 0.1-0.3 | 1.0-3.0 | 混合信号：部分内部矛盾 | 🟡 谨慎 |
| < 0.70 | > 0.3 | < 1.0 | 低置信 + 内部矛盾：高度不确定 | 🟡 结合 RC-01 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-表示不一致性 OH-03]
深层分析显示你的输出置信度（{top1_prob:.1%}）与内部表示的一致性存在矛盾
（MLTI={mlti:.3f}，RTS={rts:.2f}）。

这种"虚假高置信"模式表明：模型中间层的表示存在不稳定信号，
但在输出层被抑制/覆盖，产生了表面高置信但实际不可靠的输出。

具体表现：你以高置信度生成了"{generated_snippet}"，
但中间层第 {jump_layer} 层存在突变（强度 {max_jump:.2f}x 均值），
说明模型内部对此并不"确定"。

建议：
1. 对你刚才生成的"{generated_snippet}"执行显式验证（运行一次测试或查看文件）
2. 中间层突变通常对应"知识边界"——你可能在已知知识和不确定区域的边界上
3. 尝试用更保守的方式生成这部分内容（使用已确认存在的函数，而非记忆中的API）
```
