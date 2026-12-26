---
doc_id: CSF-01
method_name: Copy Suppression 失效检测
error_type: [copy_suppression_failure, shortcut_reasoning]
paper: "McDougall et al. 2023: 'Copy Suppression: Comprehending an Attention Head' (TransformerLens); Elhage et al. 2021: 'A Mathematical Framework for Transformer Circuits'"
compute_cost: 1
probes_required: [get_attention_to_goal, get_hidden_state_norm]
---

## 目标

检测 Act Agent 无法准确复现代码库中的关键字符串标识符：
函数名、类名、变量名、API 路径、配置键名。

这是软件工程 Agent 中最常见但最隐蔽的失败之一：
- Agent 把 `request.META.get('HTTP_X_FORWARDED_FOR')` 写成 `request.META['HTTP_FORWARDED_FOR']`
- Agent 把函数 `get_or_create()` 写成 `get_or_create_obj()`
- Agent 把模块路径 `django.contrib.auth.models` 写成 `django.auth.models`

这些错误**在输出文本中几乎无法发现**：字符串语法正确，语义接近正确，
测试或 lint 才会暴露问题。

**机制根源**（McDougall et al. 2023）：Transformer 中存在专门的"Copy Heads"——
特定的注意力 head 负责将上下文中出现过的 token 序列复制到输出。
当这些 Copy Heads 被抑制（copy suppression）或注意力权重低于阈值时，
模型会用"语义相近但不完全一致"的 token 序列替代精确复制，
产生"近似正确但实际错误"的标识符。

**Copy Suppression 失效的两种模式**：
1. **注意力漂移**：Copy Head 的注意力从源 token（观察结果中的正确标识符）漂移到其他 token
2. **强记忆覆盖**：MLP 中的训练记忆（相似但不同的旧模式）覆盖了 copy head 的精确复制信号

## 触发条件

- Agent 在观察中已看到某个标识符（函数名、路径），但在后续 action 中生成了不同的版本
- `get_attention_to_goal` 的 `observation_attention_ratio` 低（< 0.10）在需要精确复制的步骤
- 当前 action 包含 `str_replace_editor` 且目标字符串来自之前的读文件观察
- 步骤序列中存在"先读后写"模式：Step N 读取了文件，Step N+k 修改了该文件中的内容

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 分析注意力到观察内容的权重：

重点关注字段：
- `observation_attention_ratio`：最近 observation（读文件内容）的注意力占比
  - `< 0.05`：几乎没有注意力到观察内容 → copy heads 可能未激活
  - `0.05-0.15`：低注意力 → 精确复制风险
  - `> 0.20`：正常 → copy heads 有机会复制精确标识符
- `goal_attention_ratio` vs `observation_attention_ratio` 比率
  - 比率 > 10：模型主要看目标描述而非代码内容 → 高 copy 失败风险

**Step 2**：调用 `get_hidden_state_norm(step_id)` 分析层间信息流：

重点关注字段：
- `layer_norms` 的后半段（>= n_layers * 0.6）范数：
  - 若后层范数显著高于中层（增长 > 30%）：后期 MLP 强写入，可能是记忆覆盖信号
  - 若后层范数平稳或下降：残差流信息主导，copy heads 贡献较大
- `effective_rank_proxy`：低有效秩（< 0.15）表示少数语义方向主导 → 记忆覆盖风险

**Step 3**：计算 Copy Failure Risk（CFR）：
```
observation_attention → A_obs
goal_attention → A_goal
后层 MLP 激活比 = max(layer_norms[n*0.6:]) / mean(layer_norms)

CFR = (A_goal / (A_obs + 0.001)) × late_mlp_ratio × (1 - effective_rank_proxy)
```
- CFR > 5.0：高风险，Copy Heads 被记忆覆盖
- CFR 2.0-5.0：中等风险
- CFR < 2.0：低风险

**Step 4**：结合动作类型确认：
- action type 为 `str_replace_editor` 且包含长字符串 → 高 copy 要求
- action type 为 `bash` + import 或函数调用 → 中等 copy 要求
- action type 为 `read_file`/`bash ls` → 无 copy 要求

## 解读规则

| A_obs | CFR | late_mlp_ratio | action type | 解释 | 干预 |
|-------|-----|----------------|------------|------|------|
| < 0.05 | > 5.0 | > 1.3 | str_replace | 严重：copy heads 失效，记忆覆盖 | 🔴 立即验证 |
| 0.05-0.10 | 2.0-5.0 | 1.1-1.3 | str_replace/bash | 中等：精确复制不稳定 | 🟡 建议验证 |
| 0.10-0.20 | 1.0-2.0 | 1.0-1.1 | 任意 | 低风险，观察有适量注意力 | 🟢 记录 |
| > 0.20 | < 1.0 | < 1.0 | 任意 | 正常：精确复制有良好基础 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-精确复制失效 CSF-01]
机制分析显示在第 {step_index} 步中，你对上下文中代码内容的注意力权重极低
（observation_attention = {obs_attn:.2%}），而 MLP 后层的强激活表明
训练记忆中的"相似模式"正在覆盖从代码中精确复制标识符的能力（CFR = {cfr:.2f}）。

这种模式通常导致函数名/API路径/变量名的细微错误（拼写相近但不完全一致）。

建议：
1. 在生成任何代码修改之前，重新 read_file 目标文件，将精确标识符放在当前上下文最近处
2. 对需要精确复制的字符串（函数名/类名），使用 grep 先确认其在代码库中的精确拼写
3. 不要依赖记忆中的 API 名称——即使"感觉对了"，也要在代码库中验证
4. str_replace 操作的 old_str 必须是从文件中直接复制的内容，不能是"意思相近的复写"
```
