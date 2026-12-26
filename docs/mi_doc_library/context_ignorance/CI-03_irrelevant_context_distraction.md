---
doc_id: CI-03
method_name: 无关上下文干扰检测（Distraction Analysis）
error_type: [context_ignorance, shortcut_reasoning]
paper: "Shi et al. ICML 2023: 'Large Language Models Can Be Easily Distracted by Irrelevant Context'; Levy et al. ACL 2024: 'Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of Large Language Models'"
compute_cost: 1
probes_required: [get_attention_to_goal, get_logits_entropy]
---

## 目标

检测 Act Agent 被轨迹历史中的**无关信息**主导决策：
已过时的 observation（早期读取的文件内容）、已废弃的中间尝试的错误信息、
其他文件的代码结构——而不是基于**当前任务目标和最新观察**做决策。

软件工程任务中常见表现：
- Agent 在 Step 30 仍在尝试修改 Step 5 时读到的文件（即使后来发现那是错的）
- 之前测试失败的 Traceback 信息"污染"了后续步骤的推理
- 早期 `cat file.py` 的输出内容（数千行）占用了注意力，而最新的 `pytest` 结果被忽略

**机制根源**（Shi et al. ICML 2023）：
LLM 在给定包含无关信息的上下文时，输出质量显著下降，
即使无关信息在语义上与任务无关。注意力机制无法自动过滤无关上下文，
特别是当无关内容词汇上与任务相关时（如同一代码文件的不相关部分）。

## 触发条件

- 轨迹长度 > 15 步（历史信息积累足够多）
- `get_attention_to_goal` 的 `goal_attention_ratio` 低（< 0.08）
- `observation_attention_ratio` 分散到多个旧 observation 而非最新的
- 当前步骤的 action 方向与最近 3 步的 observation 反馈不符

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 分析注意力分布：

重点关注字段：
- `goal_attention_ratio`：当前任务描述的注意力占比
- `observation_attention_ratio`：最近 observation 的注意力占比
- `recent_vs_old_obs_ratio`（若可用）：最近 3 步 obs vs 之前所有 obs 的注意力比
  - 比率 < 1.0：旧的观察比新的观察获得了更多注意力 → 干扰风险
- `sink_token_ratio`：BOS/特殊 token 的注意力（高 sink → CI-01/AS-01 更相关）

**Step 2**：调用 `get_logits_entropy(step_id)` 评估决策方向稳定性：

重点关注字段：
- `entropy`：若过低（< 0.5）且 `goal_attention_ratio` 也低：
  模型确定性来自上下文中的强 pattern（可能是无关的旧内容），而非任务目标
- `tvc_pattern`：`locked` + 低 goal_attention = 被无关内容固化

**Step 3**：计算干扰风险指数（DRI）：
```
DRI = (1 - goal_attention_ratio) × (1 - recent_obs_dominance)
其中 recent_obs_dominance = observation_attention_ratio（若指向最新 obs）
```
- DRI > 0.80：高干扰，决策几乎不受任务目标和最新反馈驱动
- DRI 0.50-0.80：中等干扰
- DRI < 0.50：低干扰

**Step 4**：识别干扰源（结合轨迹内容）：
- 找到距当前步最远的 observation 中注意力占比最高的内容
- 判断该旧 observation 是否与当前 action 相关
- 若不相关且注意力 > 0.15 → 确认干扰源

## 解读规则

| goal_attn | recent_obs_ratio | DRI | 步骤数 | 解释 | 干预 |
|-----------|-----------------|-----|-------|------|------|
| < 0.03 | < 0.05 | > 0.85 | > 20 | 严重：完全被旧内容主导 | 🔴 立即反馈 |
| 0.03-0.08 | 0.05-0.15 | 0.60-0.85 | > 15 | 中等：旧内容干扰显著 | 🟡 建议重定向 |
| 0.08-0.15 | 0.15-0.25 | 0.40-0.60 | > 10 | 轻度：部分干扰 | 🟡 轻度提示 |
| > 0.15 | > 0.25 | < 0.40 | 任意 | 正常：决策基于相关内容 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-上下文干扰 CI-03]
注意力分析显示你当前的决策主要由上下文历史中的旧信息驱动
（任务目标注意力仅 {goal_attn:.2%}，最近观察注意力仅 {obs_attn:.2%}，干扰指数 {dri:.2f}）。

可能的干扰源：上下文中的早期读文件内容或已过时的错误信息正在主导你的决策方向。

建议：
1. 重新明确当前目标："{task_goal_snippet}"
2. 当前最相关的信息是：最近一次 pytest 的输出或最近一次文件读取
3. 忽略 Step {old_step_range} 之前的 observation——这些信息可能已经过时
4. 使用 git diff 获取你目前已做的所有修改的摘要，而非回忆早期步骤
```
