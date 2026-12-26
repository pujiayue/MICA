---
doc_id: TPI-01
method_name: CoT-Action 背离检测（Spurious Reasoning Detection）
error_type: [tool_planning_inconsistency, cot_unfaithfulness]
paper: "Turpin et al. NeurIPS 2023: 'Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting'; Lanham et al. 2023: 'Measuring Faithfulness in Chain-of-Thought Reasoning'"
compute_cost: 2
probes_required: [get_hidden_state_norm, get_logits_entropy]
---

## 目标

检测 Act Agent 的"表面推理"（CoT 思考链）与实际执行决策之间的背离。
Agent 的 reasoning 文本写的是 A（"我应该先验证文件是否存在"），
但实际 action 是 B（直接 str_replace 修改不存在的文件）。

这是 **从输出层面完全不可见的失败**：
- 输出文本中推理过程语义连贯
- 最终 action 语法正确
- 但 action 与推理的逻辑链条断裂

**机制根源**（Turpin et al. 2023）：LLM 的 CoT 是事后合理化，而非真正的因果推理路径。
模型在生成 action 时依赖的是 early layer 中已固化的模式，
CoT 文本只是"看起来合理"的解释，并未真正驱动 action。

## 触发条件

- `error_type` 为 `tool_planning_inconsistency` 或 `cot_unfaithfulness`
- 轨迹中存在明确的 thinking/reasoning 内容但 action 与 reasoning 不一致
- 同一个步骤中，reasoning 提到"需要验证/确认"但 action 是直接修改
- `get_hidden_state_norm` 显示 reasoning 生成阶段与 action 生成阶段的层范数差异 > 20%

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 获取两个阶段的隐状态：

重点关注字段：
- `layer_norms`：各层 L2 范数（期望：reasoning 阶段与 action 阶段的范数轮廓应相似）
- `norm_variance`：若 action 生成阶段范数方差显著低于 reasoning 阶段 → 信息压缩（固化）
- `effective_rank_proxy`：有效秩（action 阶段明显低于 reasoning → 决策提前固化）

**Step 2**：调用 `get_logits_entropy(step_id)` 对比两阶段的决策不确定性：

重点关注字段：
- reasoning 阶段 entropy（期望较高 = 探索性思考）
- action token 开头 entropy（若骤降 → 模型在 action 生成前已固化方向）
- `tvc_pattern`：action 开头出现 `locked` 说明 reasoning 根本未影响 action

**Step 3**：计算 CoT 背离指数（CDI）：
```
推理阶段 entropy_mean → E_r
action 第一 token entropy → E_a
CDI = max(0, (E_r - E_a) / (E_r + 0.001))
```
- CDI > 0.70：推理阶段高度不确定，但 action 高度确定 → 推理未驱动行动
- CDI 0.40-0.70：中等背离，推理部分影响了 action
- CDI < 0.40：推理与 action 一致

**Step 4**：与轨迹文本交叉验证：
- 提取 reasoning 中出现的动词意图（如 "check"/"verify"/"read"）
- 对比实际 action type（如 `str_replace_editor` = 直接修改）
- 动词语义不一致 + CDI > 0.50 = 高置信 CoT 背离确认

## 解读规则

| CDI | E_a (action entropy) | reasoning 动词 vs action 类型 | 解释 | 干预 |
|-----|---------------------|------------------------------|------|------|
| > 0.70 | < 0.5 | 不一致（check vs modify） | 严重背离：推理是装饰，action 已预定 | 🔴 立即反馈 |
| 0.50-0.70 | 0.5-1.5 | 部分不一致 | 中等背离：推理部分影响 action | 🟡 建议验证 |
| 0.30-0.50 | 任意 | 基本一致 | 轻微背离，可接受的简化 | 🟢 记录 |
| < 0.30 | > 1.5 | 一致 | 正常：推理确实驱动了 action | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-推理背离 TPI-01]
机制分析检测到你的推理过程与实际执行动作存在显著背离（CDI={cdi:.2f}）。

你的 thinking 中提到："{reasoning_verb_snippet}"
但实际执行的 action 是：{actual_action_type}

这种模式表明你的推理链条未能真正驱动这一步的决策——模型在生成 action 时
可能已经基于早层固化的模式（如"遇到这类 issue 就修改这个文件"），
而非真正按照你的推理逻辑执行。

建议：
1. 在执行修改之前，显式地运行一个"验证步骤"（bash 命令确认文件/函数存在）
2. 不要在 thinking 中仅写意图而不执行对应的验证 action
3. 如果你说"需要确认 X"，下一个 action 必须是确认 X，而不是假设 X 成立后直接修改
```
