# MICA L2 正式更正：双阈值自适应监控与当前步骤重做

> 2026-09-21 用户确认的现行算法。2026-09-17 的 `L2-AgentTracer`、
> `L2-LLMJudge` 及 `l2_repaired_v2` 是已完成的**历史定位器方案**，其工件和
> 官方结果保留原版本名，不能改名或继承为本算法结果。本算法机器 ID 为 `L2`，
> 协议 ID 为 `l2_adaptive_current_step_v3`；目前尚无本协议的官方准确率。

部署状态（2026-09-22）：本地 `MICA/code_ready` 与
`gaoling_138_vpn:/new_disk4/jiayue_pu/MICA/code_ready` 已同步当前步骤协议；138
完成语法检查、20 项定向测试和 OpenHands 正式环境导入/协议断言。正式新入口
`run_new_l2_swe_lite.py` 只接受机器 ID `L2`；`L2-AgentTracer` 与
`L2-LLMJudge` 仅保留历史工件身份，不能从当前入口启动。正式实验仍须先按模型、
数据集和执行阶段冻结 train/dev 双阈值，不能借用旧定位器版阈值或测试结果。

## 唯一有效的信息流

```text
Act Agent 正常执行
→ 起初每 5 个已执行 action 测一次实时 MI/风险指标（第 5、10、15…步）
→ 任一冻结指标越过阈值 1：从当前监测点起转为每一步监测
→ 任一冻结指标越过更严格的阈值 2：直接分析当前 action/observation
→ 对当前步骤运行真实 MI probes，检索同数据集 train-only 冻结 skills
→ 把 MI 机制解释及匹配 skills 交给 Act Agent
→ 仅撤销该 action 的副作用与会话事件，恢复其动作前状态
→ Act Agent 重新生成并实际执行这**一个当前步骤**的替代 action
→ 继续执行；最终仍由独立官方评测决定 case 是否 resolved
```

L2 不调用 AgentTracer、LLM-as-Judge 或其他错误定位器，不生成历史候选步、
不搜索窗口、不选择更早的回放位置。这里的“恢复”只为替换**当前已执行 action**：
保留之前所有已接受步骤；错误 action/observation 不作为有效历史保留。

## 门控的精确定义

- `threshold1`/`threshold2` 是按模型、数据集和 explore/edit/test 阶段分别冻结的
  两级界限。支持 `entropy_norm`、`entropy_delta`、`top1_prob`、
  `top1_top2_margin`、`goal_alignment`、`goal_alignment_delta`；任一有真实探针的
  指标达到对应级别即越界。高熵/熵增量用 `>=`；低概率、低 margin、低目标
  注意力及其下降用 `<=`。每个阶段必须至少提供两级归一化熵阈值，且阈值 2
  必须严格比阈值 1 更危险。
- 稀疏期仅在 `step_index % 5 == 0` 计算真实探针；未采样的动作不调用 MI，
  记录 `not_sampled`。在第 5 步同时越过两级时，当场介入该第 5 步。
- 一旦越过阈值 1，本 case 后续一直逐步监测；不因单次指标回落就在
  5 步/1 步之间振荡。新 case 重新从 5 步监测开始。
- 达到阈值 2 才进行 MI/skills 当前步干预。**没有**“工具非零退出码直接
  调 locator/回滚”旁路；工具 observation 可用于当前步骤 MI 分析，但不
  绕过两级阈值。
- 强干预次数上限当前实现默认为 **10 次/case**（可配置，正式值仍须在 train/dev
  冻结），是安全上限不是目标次数；
  到上限继续逐步监测并记 `warn_cap_reached`，不再自动重做。没有定位器弃权、
  历史窗口或 4 步检查冷却。本协议每次只重做 **1 个 action**。
- 全部原始及替代 action 都消耗原 Act 总预算（当前 SWE 设置最多 500 次），
  恢复会话状态不退还已用 token/时间/action 成本。

阈值不能从既有 locator 版 v2 的阈值或其 test150 结果直接借用。训练入口
`scripts/calibrate_l2_adaptive_current_step.py` 需分别传入冻结的 `--train-ids`
与 `--test-ids`（适配 train150/test150 和 train350/test50 等不同划分），只接受
train ID 中的真实探针
观测，要求显式给出两级负例分位数并拒绝覆盖已冻结 manifest；其产物还需
在独立 dev 上验收检查频率、阈值 2 precision/recall、对 baseline-resolved
的干预率和成本，再启动 held-out all-test。尚未冻结的新阈值不在本文件伪填
数值。

## 当前步骤干预与计数

阈值 2 触发后，MI/skill 分析只接受 `current step_id/step_index`；缺少真实
probe、MI 方法卡或未运行 skill retrieval 时 fail closed，保留原步骤并记录
原因。没有匹配 skill 时显式记 `no_skill_match`，不得捏造经验。

重做前同时快照 workspace、conversation、action/observation、工具状态、游标
和剩余预算；当前 action 的替代动作必须实际生成并执行。没有生成/执行时恢复
原步骤，恢复失败则终止该 case 并标记基础设施异常。逐步记录
`current_step_reexecution_success`，它**不等于**相关测试通过，更不等于最终
`resolved`。最终官方 TestSpec 仍在完整 case 结束后评估。正式实验必须在完整
held-out test（包括 baseline 成功 case）运行，并报告 recovery、regression、
retention、net resolved、两级越界次数、监控密度、强干预次数、重做执行率、
空 patch 和 token/时间成本。

## 代码边界与历史结果

- 当前算法：`mica/evaluation/adaptive_current_step_l2.py`、
  `mica/evaluation/new_l2_live_runtime.py`、`mica/evaluation/dual_agent_runner.py`；
  `scripts/run_new_l2_swe_lite.py --method L2` 必须使用独立输出目录和本协议
  的冻结双阈值 manifest。
- 已完成的 GPTOSS-20B SWE-Lite test150 `l2_repaired_v2` 官方 50/150、52/150
  只代表旧 locator 版两臂；不得写入当前 `L2` 的结果格。旧代码与原始工件
  留作可审计历史，不自动重跑或覆盖。
- L1 仍可使用 AgentTracer/LLM-as-Judge 作失败后的定位；这一差别不再延伸
  到 L2。L3 仍为 case 前经验注入，不受本次更正影响。
