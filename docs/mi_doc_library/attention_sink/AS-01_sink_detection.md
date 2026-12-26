---
doc_id: AS-01
method_name: Attention Sink 定量化
error_type: [attention_sink, context_ignorance]
paper: "Xiao et al. ICLR 2024: 'Efficient Streaming Language Models with Attention Sinks'; ICLR 2025 Spotlight: 'When Attention Sink Emerges'"
compute_cost: 1
probes_required: [get_attention_to_goal]
legacy_error_types: [missing_context, wrong_file]
---

## 目标

检测注意力是否过度集中在序列开头的无语义 token（BOS、空格、标点）上，
导致真正有意义的内容（issue 描述、错误信息、文件内容）获得极少注意力。

**关键发现（ICLR 2025 Spotlight）**：Attention Sink 在中层（layer 20-40 of 64）最强，
不应只看末层注意力——末层看起来正常，但中层的信息丢失已发生。

## 触发条件

- `error_type` 为 `attention_sink` 或 `context_ignorance`
- `get_attention_to_goal` 返回 `sink_token_ratio > 0.40`
- 当前步骤轨迹长度 > 15 步（长轨迹后 sink 效应加剧）

## 分析步骤

**Step 1**：调用 `get_attention_to_goal(step_id)` 获取注意力分布：

重点关注字段：
- `sink_token_ratio`：BOS/特殊 token 占总注意力的比例
- `goal_attention_ratio`：issue 描述 token 的注意力占比
- `observation_attention_ratio`：最近 observation 的注意力占比
- `mid_layer_sink_ratio`（若可用）：中层（1/3 到 2/3 层）的 sink 比率

**Step 2**：计算有效信息占比：
- `useful_attention = goal_attention_ratio + observation_attention_ratio`
- `sink_dominance = sink_token_ratio / (useful_attention + 0.001)`
- `sink_dominance > 5.0`：sink 占据信息注意力的 5 倍以上 → 严重 Sink 问题

**Step 3**：判断 sink 是否"有害"（区分功能性 sink 和有害 sink）：
- 若 `goal_attention_ratio < 0.02` 且 `observation_attention_ratio < 0.05`：有害 sink（信息处理受损）
- 若 `goal_attention_ratio > 0.05`：即使 sink 存在，任务信息仍有足够注意力 → 功能性 sink

**Step 4**：结合步骤数评估严重性：
- 步骤 < 10：sink 影响较轻（上下文短）
- 步骤 10-20：中等风险，sink 开始显著影响信息处理
- 步骤 > 20：高风险，sink 效应随序列长度加剧

## 解读规则

| sink_ratio | useful_attention | 步骤数 | 解释 | 干预 |
|-----------|-----------------|-------|------|------|
| > 0.60 | < 0.05 | 任意 | 极端 sink，任务信息几乎不可达 | 🔴 立即反馈 |
| 0.40-0.60 | < 0.10 | > 15步 | 严重 sink，长轨迹信息丢失 | 🟡 强烈建议 |
| 0.30-0.40 | 0.10-0.15 | > 10步 | 中等 sink，部分信息处理受损 | 🟡 轻度提示 |
| < 0.30 | > 0.15 | 任意 | 正常范围 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-注意力沉没 AS-01]
注意力分析显示 {sink_token_ratio:.1%} 的注意力集中在序列开头的无语义 token 上，
而对 issue 描述的注意力仅为 {goal_attention_ratio:.2%}，
对最近 observation 的注意力仅为 {observation_attention_ratio:.2%}。

在 {current_step} 步的长轨迹中，这种"注意力沉没"现象会导致模型实际上无法有效利用上下文。

建议：
1. 明确重申你的任务目标："{issue_title_snippet}"
2. 将关键信息压缩到当前 action 的最开头，让模型更容易在下一步关注到
3. 如果文件较大，使用 grep 提取关键行而非读取整个文件，减少注意力稀释
4. 考虑使用 git diff 获取最小化的修改视图，而非读取完整文件
```
