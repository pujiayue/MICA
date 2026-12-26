---
doc_id: GD-02
method_name: 残差流方向漂移检测（Residual Stream Direction Tracking）
error_type: [goal_drift, representation_collapse]
paper: "Elhage et al. 2021: 'A Mathematical Framework for Transformer Circuits' (Anthropic); Olsson et al. 2022: 'In-context Learning and Induction Heads'; Merullo et al. ICLR 2024: 'Circuit Component Reuse Across Tasks and Scales'"
compute_cost: 2
probes_required: [get_hidden_state_norm, get_attention_to_goal]
---

## 目标

追踪 Agent 在多步执行过程中"任务方向"在残差流中的持续性。
当 Agent 执行了 20+ 步后，其内部表示可能已经从"完成任务 X"漂移到"执行当前操作模式"，
导致每一步单独看都合理，但整体方向已偏离原始任务目标。

**Elhage et al. 2021 框架核心**：
Transformer 中的残差流（residual stream）是信息积累的主干道。
每层 attention head 和 MLP 向残差流中"写入"信息。
当任务相关的信息逐渐被后续操作信息覆盖，残差流中的"任务方向"减弱，
模型开始按"当前情境的典型行为模式"执行，而非"针对当前任务"执行。

**与 GD-01（CKA 漂移）的区别**：
- GD-01 检测相邻步骤之间的表示相似性变化（跨步漂移）
- GD-02 检测单步内残差流中"任务信号强度"的减弱（层内信号衰减）

## 触发条件

- 轨迹步骤数 > 20
- Agent 开始重复之前做过的操作（循环迹象）
- `get_attention_to_goal` 的 `goal_attention_ratio` 呈现下降趋势（跨步对比）
- 当前步骤的 action 与任务初始描述的相关性降低

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 分析残差流层间结构：

重点关注字段：
- `layer_norms`：各层范数
- 计算"前后层不对称性"（PTA）：
  ```
  first_third = mean(layer_norms[:n//3])
  last_third = mean(layer_norms[2*n//3:])
  
  PTA = (last_third - first_third) / (first_third + 0.001)
  ```
  - PTA > 0.5：后层对残差流的贡献显著大于前层 → 操作性信息覆盖任务信息
  - PTA 0.1-0.5：正常范围，后层轻微增强
  - PTA < -0.1：前层信息保留良好（任务目标仍在残差流中）

- 计算"目标持续性代理"（TCP）：
  ```
  TCP = layer_norms[n//3] / (max(layer_norms) + 0.001)
  ```
  - TCP > 0.7：目标信息在中层仍有强表示
  - TCP < 0.4：目标信息已在前层被稀释

**Step 2**：调用 `get_attention_to_goal(step_id)` 获取目标注意力：

重点关注字段：
- `goal_attention_ratio`：当前对任务目标的注意力
- 若与 Step 1 中 TCP < 0.4 同时成立：**双重信号**确认目标漂移

**Step 3**：多步趋势分析（若可用多步数据）：
- 对当前步和前 3 步的 `goal_attention_ratio` 计算趋势：
  - 持续下降趋势 + 当前值 < 0.05：目标持续漂移
  - 突然下降（上一步 > 0.10，当前 < 0.03）：突变性漂移

**Step 4**：判断漂移类型：
- **渐进漂移**（PTA高 + TCP低 + 注意力逐步下降）：随步骤累积的操作模式覆盖
- **突变漂移**（PTA正常但注意力骤降）：某个特定 observation 触发了模型的"新情境"
- **表示崩溃**（layer_norms 整体低 + effective_rank < 0.1）：→ RC-01 更相关

## 解读规则

| PTA | TCP | goal_attn | 步骤数 | 解释 | 干预 |
|-----|-----|-----------|-------|------|------|
| > 0.5 | < 0.4 | < 0.03 | > 20 | 严重漂移：任务信号已被操作模式完全覆盖 | 🔴 立即重定向 |
| 0.3-0.5 | 0.4-0.6 | 0.03-0.08 | > 15 | 中等漂移：任务信号减弱 | 🟡 提醒目标 |
| 0.1-0.3 | 0.6-0.7 | 0.08-0.15 | > 10 | 轻度漂移，仍在可控范围 | 🟡 轻度提示 |
| < 0.1 | > 0.7 | > 0.15 | 任意 | 正常：任务目标在残差流中保持良好 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-目标漂移 GD-02]
残差流分析显示在第 {step_index} 步（共 {total_steps} 步），
你的内部表示中"任务目标信号"已显著减弱
（TCP={tcp:.2f}，PTA={pta:.2f}，goal_attention={goal_attn:.2%}）。

这意味着你的决策正越来越多地由"当前操作情境的典型模式"驱动，
而非针对原始任务目标的定向推理。

你的原始任务是："{original_task_snippet}"
你已进行了 {step_index} 步，当前方向是："{current_action_type}"

建议：
1. 暂停当前方向，回顾原始任务要求
2. 运行目标测试检查是否已接近解决：`python -m pytest {fail_to_pass_test}`
3. 若当前路径已经偏离，用 git diff 查看所有修改，评估是否需要 git checkout -- 重置部分文件
4. 用一句话明确写出：当前这一步是否直接服务于解决 issue？
```
