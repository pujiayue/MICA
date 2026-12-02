# 第三章 方法：MICA 分层机制诊断、在线纠错与经验注入框架

## 3.1 问题定义

给定任务实例 (x)、环境 \(\mathcal E\) 和 Act Agent (A_\theta)，执行产生轨迹

\[
\tau=[(o_0,a_0,r_0),\ldots,(o_{T-1},a_{T-1},r_{T-1})].
\]

任务结果只由外部验证器 (V(x,y)\in\{0,1\}) 判定。以 SWE-bench 为例，(y) 是补丁，(V) 是固定 instance image 中的官方测试。

MICA 不更新基础模型参数。它使用训练集上冻结的机制分析 skills、MI 方法卡和经外部验证的 L1 成功经验，在三个不同介入时机上研究失败恢复：L1 是失败后的机制诊断与 rewind，L2 是执行中的外部监控与当前步骤重做，L3 是 case 开始前的选择性抽象经验注入。三层是三种正式算法，不是“依次多加一个组件”的嵌套消融。

## 3.2 数据、冻结工件与隔离边界

当前 SWE-bench 协议固定为：

| 数据集 | skills 训练集 | 正式测试集 | 交集 |
| --- | ---: | ---: | ---: |
| SWE-bench Verified | 350 | mini-50 | 0 |
| SWE-bench Lite | 150 | 150 | 0 |

Verified 训练集不是 450。冻结的 350 个 ID 由旧 train350 中不属于 mini-50 的 315 个 ID，加上旧 test150 中不属于 mini-50 的 35 个 ID 构成；被 mini-50 命中的 35 个旧训练 ID 已移除。冻结 ID、替换清单和 SHA256 记录在 `data/splits/skills_train_mini50_protocol_20260824/manifest.json`。测试阶段不得读取测试标签、gold patch 或测试轨迹来更新 skills、经验库、阈值或 taxonomy。

每个数据集独立训练和冻结以下工件：

- 机制分析 skills 库 \(\mathcal S\)，测试时固定只读；
- MI 方法卡库 \(\mathcal D_{\mathrm{MI}}\) 及其直接探针配置；
- 从正式 L1 训练成功中提炼的经验库 \(\mathcal K_{L1}\)；
- L2 熵门控阈值及其训练集校准清单；

## 3.3 Ground-truth-assisted 训练重试

Ground truth 只用于训练 split 上的 locator 纠偏，不是正式测试输入，也不是直接生成答案的
捷径。一个训练 case 只有在已经完成一次合法的无 GT 机制分析与恢复、外部验证仍失败且结果
ledger 明确标记为可继续的语义失败时，才可进入 GT-assisted 重试。基础设施失败、轨迹损坏、
测试 ID、已经使用过 GT 的 case 或已经成功恢复的 case 均不具备资格。

重试时 reference patch 仅附加到 LLM locator prompt，帮助它在**原失败轨迹中真实存在的
步骤**里找出最早因果偏离，并输出同样的 4--6 个候选。reference patch 不传给 Act Agent，
不替代逐候选 Top-3 skills 检索、MI 方法选择、真实 probe、根因 feedback、clean-workspace
rewind 或官方外部验证。只有重试后的 replay 被外部验证为成功，相关 `NOPE/UPDATE/ADD`
proposal 才可原子提交；ledger 同时记录训练 ID、GT 来源、使用次数与验证协议。冻结前再次
检查全部来源属于 train manifest 且与 held-out ID 零交集。

## 3.4 LLM locator：候选错误定位与类型判别

L1 的 locator 是召回优先的两阶段 LLM 定位器，不把最后一个报错步骤直接当成根因。第一阶段读取任务描述及完整失败轨迹；每个 step 输入 `step_index`、`action_type`、最多 500 字符的 action 和最多 250 字符的 observation，输出按置信度降序排列的 4--6 个候选。核心 prompt 如下（测试时 `{training_supervision}` 为空）：

```text
System: You are an expert software engineering agent debugger. Analyze the
execution trajectory of a coding agent that FAILED to fix a software bug.
Identify 4-6 candidate steps that could be the ROOT CAUSE -- where the agent
first made a wrong decision.

ROOT CAUSE is the first wrong file/function, unverified hypothesis, ignored
critical evidence, irreversible bad commitment, or skipped diagnostic step.
A later failed test/exception is a SYMPTOM and must not be returned. Environment
installation and missing-dependency steps are also not root causes.

For each candidate return exactly:
{"step_index": int, "reason": str,
 "error_type_hint": one_of_11_types, "confidence": float}
Return 4-6 candidates sorted by confidence as JSON only.

User: Software Task: {task}
{training_supervision}
Here is the full execution trajectory: {steps_text}
1. Briefly infer the correct approach.
2. Find where the agent first deviated from it.
3. Return 4-6 candidate root-cause steps, not failure symptoms.
```

训练中首次恢复失败时，`{training_supervision}` 才会附加 reference patch，并明确要求 locator 只返回原轨迹中真实存在的步骤、优先最早因果偏离。该内容永不进入测试 prompt。推理使用 `temperature=0`、本地模型关闭 thinking template，最多解析重试 3 次。输出先检查步骤边界并按 step 去重；非规范类型映射为 `other`，环境/安装步骤置信度乘 0.4。只有 LLM 连续三次无法产生合法 JSON 时，才以 5 个均匀位置、`other`、0.2 置信度作显式低置信 fallback，并写入审计。

第二阶段对每个候选分别输入 locator reason、实际 action 和 observation，再由同类 LLM 做 11 类单标签分类。其 JSON schema 为 `error_type`、`confidence`、`evidence` 和 `reasoning`；最终候选置信度由 locator 与分类器置信度按 0.4/0.6 合成。11 个规范类型及判据如下：

| 错误类型 | 判据摘要 |
| --- | --- |
| `early_commitment` | 在前段未经验证便锁定错误方向，后续均沿错误前提展开 |
| `context_ignorance` | 未读取关键代码、测试、traceback 或 observation 就行动 |
| `goal_drift` | 长轨迹中逐渐偏离原 issue，转而修复症状或无关问题 |
| `attention_sink` | 注意集中在重复分隔符、空信息 token 或无关片段 |
| `representation_collapse` | 重复操作后内部表示退化，输出循环且质量下降 |
| `overconfident_hallucination` | 高置信使用不存在 API、错误签名或虚构行为 |
| `cot_unfaithfulness` | 推理所述方案与实际工具调用或代码修改不一致 |
| `shortcut_reasoning` | 依赖关键词/文件名等表面模式，未追踪真实代码逻辑 |
| `tool_planning_inconsistency` | 声称使用工具或验证步骤，但实际调用另一工具或直接跳过 |
| `knowledge_boundary_exceeded` | 把不熟悉库错误类比为熟悉系统并作出错误 API 假设 |
| `copy_suppression_failure` | 从上下文复制了错误标识符或代码片段到不适用位置 |

第一阶段 prompt 内也列出这 11 类的短定义；第二阶段 prompt 为每类提供两个 SWE-bench 风格示例。`error_type_hint` 只决定后续 MI 卡候选集合，不是 ground truth，也不能绕过真实探针。

## 3.5 Skills 的训练、冻结与 FAISS Top-3 检索

### 3.5.1 Skill 数据结构

一个 analysis skill 包含 `skill_id/name/version`、`applicable_error_types`、`description`、`analysis_procedure`、`tool_calls`、`success_criteria`、`trigger_keywords`、`gotchas`、例子和论文来源，并保存 `usage_count/success_count`、版本历史及 `source_cases`。每个来源证据至少记录训练 task、轨迹相对路径及 SHA256、训练事件、恢复轮次和外部验证协议。固定的 `skill_feedback_summary` 只负责把证据压缩为 Act feedback，不参与正式 Top-3 诊断检索。

### 3.5.2 增量训练方法

Skills 训练复用原始 Act 轨迹，不重新生成历史轨迹。流程为：

1. 按冻结 manifest 扫描完整 train350/train150，并迁移仍合法的历史成功 result、skills、memory 与来源 hash；
2. 原始 `resolved` 轨迹写入对比成功 memory；原始 `unresolved` 轨迹进入 locator、候选级 MI、feedback 和 rewind；
3. CA 对当前经验提出 `NOPE`（已有 skill 可直接复用）、`UPDATE`（扩展适用边界或步骤）或 `ADD`（新建机制 skill），但此时只形成 proposal，不写库；
4. Act 在 clean base workspace 中按 feedback 重做，固定 official instance image 是唯一 commit gate；
5. 仅当外部验证 `resolved=true` 时提交 proposal：`NOPE` 增加一次经验证观察，`UPDATE` 提升版本并保留旧历史，`ADD` 创建新 skill；失败恢复不得污染库；
6. 成功 replay 同时进入 contrastive memory，feedback 经验经去 task ID、绝对路径、具体 patch 和答案后缓存；至少两个独立成功观察才允许合并为更一般经验，Jaccard 大于 0.7 的近重复仅累计证据；
7. 首次语义恢复失败的训练 case 进入 3.3 节 ground-truth-assisted locator，之后仍执行相同 MI、feedback、rewind 和外部验证，不能凭 reference patch 直接写 skill；
8. 训练闭合时检查全部 train ID 已覆盖、无 test 来源、无未清基础设施队列、至少 3 个 analysis skills 加 1 个 feedback skill，然后写不可变 manifest 并冻结只读。

这是一种“验证后记忆”的在线归纳过程，不是梯度训练基础模型。训练集恢复成功是 skill 更新的必要条件；locator/Judge 判断正确但最终补丁失败仍不提交。

### 3.5.3 候选级检索方法

每个候选 (c_j) 都构造独立查询，而不是用 4--6 个候选拼成一条共享查询：

```text
Task + candidate step index + classified error type + locator reason
+ current action type/content + current observation
```

索引文本由 skill name、适用错误类型、description、analysis procedure、trigger keywords 和 gotchas 拼接。当前离线编码器使用 4096 维确定性 hashing 特征：word unigram 权重 1.0、word bigram 0.75、character trigram 0.25，BLAKE2b 决定维度和符号，然后 L2 归一化。索引为真实 FAISS `IndexFlatIP`；同一归一化空间中的内积即余弦相似度：

\[
s(q_j,s_i)=\hat q_j^\top\hat v_i
=\frac{q_j^\top v_i}{\lVert q_j\rVert_2\lVert v_i\rVert_2}.
\]

正式主实验对每个候选恰好返回 Top-3 analysis skills；不叠加关键词、仓库、使用次数或成功率 boost。少于 3 个合法冻结 analysis skills、FAISS 不可用或历史 list/string 字段无法规范化都会 fail closed，不能退化为伪 cosine 或空 skills。CA 读取每个 Top-3 的 ID、cosine、适用场景、分析步骤、成功准则和 gotchas，并把它们作为经验先验，而不是把相似度当作根因分数。

## 3.6 MI 库的组成、结构与方法选择

### 3.6.1 可执行 MI 方法卡

当前文献综述覆盖 18 篇来源，其中实现为 17 张可执行方法卡；“18 篇文献”与“17 张可执行卡”不能混写。每张 Markdown 卡的 YAML frontmatter 记录 `doc_id`、方法名、规范/历史错误类型、论文、计算成本与所需 probes，正文固定包含目标、触发条件、分析步骤、解读规则和 Act feedback 模板。

| 类别 | 方法卡（17 张） | 主要错误类型/探针 |
| --- | --- | --- |
| 输出置信与 logits 动态 | EC-01 Logit Lens；OH-01 TVC；OH-02 P(True) | early commitment / hallucination；logits，部分 hidden |
| 注意、上下文与复制 | AS-01 Attention Sink；CI-01 PMS；CI-02 ReDeEP；CI-03 Distraction；CSF-01 Copy Suppression；SR-01 MLP Memory | attention/context/copy/shortcut；attention、logits、hidden |
| 表示、残差与知识边界 | EC-02 Knowing Before Saying；GD-01 CKA；GD-02 Residual Drift；KBE-01 Knowledge Boundary；OH-03 Truth Geometry；RC-01 Effective Rank | drift/collapse/knowledge/hallucination；hidden、attention、logits |
| 推理—行动一致性 | CF-01 CoT Truncation；TPI-01 CoT–Action Divergence | CoT/tool planning；hidden、logits |

这四个互斥大类同时用于第四章的 leave-one-category-out 敏感性实验。卡与 error type 是多对一/多对多映射，例如 `context_ignorance` 可由 CI-01/02/03 解释，CA 必须再根据当前步骤场景选卡。

### 3.6.2 探针与选择规则

当前直接探针为：logits entropy、top-1/top-5 probability 与截断 (k)；目标/最近工具 observation 的 attention；指定层 hidden-state norm 与相对参照 anomaly。attention 与 hidden-state 必须来自被测模型 forward pass 的真实 hook，logits 来自同一 serving 请求的 top-k log-probabilities。带 `_mock=true`、`_approx=true`、空数组或 hook 错误的量不能进入正式结果；所需 hook 不可用时记 `MI_INFRASTRUCTURE` 并重试，而不是写零。

对候选 (c_j=(t_j,e_j,r_j))，先按规范错误类型和 `compute_cost <= B_MI` 过滤，再用任务、step、action、observation 和 locator reason 构成场景 (W_{t_j})。卡的目标与触发条件和场景做 token-overlap；若卡含 step 阈值且当前步满足则加 3，不满足减 2；同分时优先成本低、再按 doc ID。主流程每个候选只选 1 张卡：

\[
d_j=\arg\max_{d:e_j\in E_d,\;cost(d)\le B_{MI}}
\bigl[\operatorname{Overlap}(W_{t_j},G_d\cup T_d)+\operatorname{StepBonus}(d,t_j)\bigr].
\]

CA 只运行所选卡声明的 probes，随后把该卡完整分析步骤与解读规则、候选 Top-3 skills、当前轨迹证据和至多 1 条相似成功 memory 一起交给机制解释器。卡告诉 CA “指标怎样才支持机制”；skills 告诉 CA “类似已验证失败通常怎样分析及避免误判”。二者职责不同。当前候选排序实现为

\[
R_j=I_j\,[0.6c^{MI}_j+0.4c^{loc}_j],
\quad I_j=\begin{cases}1,&\text{机制显著}\\0.3,&\text{不显著}\end{cases},
\]

并保存所有候选的 doc、skills、probe 原值和分数供审计。最高分候选仍需满足“最早因果偏离而非后续症状”的 prompt 约束；MI 只是候选间的机制证据，不替代代码语义判断。

## 3.7 正式 L1：失败后的候选级机制诊断与 rewind

L1 在一次完整执行被外部验证为失败后启动。其算法为：

1. Direct-LLM locator 对失败轨迹初筛 4--6 个候选错误位置和错误类型；
2. 针对当前 case 和每个候选分别检索冻结 FAISS cosine Top-3 skills；
3. Critical Agent 针对每个候选，根据错误类型、MI 文档适用场景和预算选择合适的 MI 方法；
4. 在候选步骤计算方法要求的真实 MI 指标；
5. 按对应 MI 文档的分析规则得到该候选的机制解释；
6. 比较所有候选的轨迹证据、skills 支持、MI 指标与解释一致性，选择最根本的一个错误位置及解释；
7. 将根因级 feedback 交给 Act Agent，从错误步骤前的有效前缀在 clean base workspace 中重做；
8. 由同一外部验证器评测恢复结果。

记候选集合为 \(C=\{c_1,\ldots,c_K\}\)，其中 \(4\le K\le6\)。根因选择可写为

\[
j^*=\arg\max_j\operatorname{RootScore}(c_j,h_j,m_j,\operatorname{Top3}(q_j,\mathcal S)).
\]

反馈只包含一个最根本错误位置、其机制解释、应避免的策略和下一次验证动作，避免把 4--6 个互相竞争的建议同时交给 Act Agent。
正式 L1 不读取跨 case contrastive memory；该组件只保留给
`analysis_memory_feedback_rewind` 历史分析臂，防止旧 MI+memory 算法混入论文 L1。

### 算法 1：正式 L1

```text
Input: failed case x, trajectory τ, frozen skills S, MI docs D
1: C ← Locator4to6(x, τ)
2: for each candidate c_j=(t_j,type_j,reason_j) in C:
3:     skills_j ← FAISS-Cosine-Top3(S, Query(x, τ, c_j))
4:     doc_j ← SelectMIDoc(D, type_j, scenario(W_tj), cost_budget)
5:     metrics_j ← RunDirectProbes(doc_j, τ, t_j)
6:     explanation_j ← InterpretWithDoc(doc_j, metrics_j, skills_j, W_tj)
7: root ← SelectMostFundamental(C, explanations, metrics, skills)
8: feedback ← RenderRootCauseFeedback(root)
9: replay ← RewindAndRedoFromBefore(root.step, feedback)
10: return ExternalValidate(replay)
```

### 3.7.1 最新 Docker 流程实例：`psf__requests-2148`

下面给出 2026-08-25 增量训练中的真实记录，用于解释完整数据流。它来自 SWE-bench Lite 训练 split，原始轨迹固定，ground-truth-assisted locator 分支仅因该训练 case 的先前恢复未成功而启用；最终 replay 由 `official_instance_image_v1` 验证为成功。它不是 held-out L1 性能结果。由于该条记录生成时 skills 尚未冻结，结果 ledger 中 `retrieved_skill_ids=[]`；为完整展示正式检索接口，下述 Top-3 是修复 list/string schema 后、使用当时同一 skills snapshot 和该候选查询做的**事后 FAISS 审计**，不能声称为该成功 replay 的因果组成。

自然语言上，这个 issue 要求把响应内容消费期间冒出的裸 `socket.error` 包装成 Requests 异常。原 agent 虽然从 traceback 看到了 `requests/models.py`，但在 step 6 做全库 `grep -n "socket" requests/*.py` 后被 `adapters.py` 的已有捕获分支吸引，后续没有围绕 traceback 中 `models.py -> iter_content -> raw.stream` 的实际传播链形成稳定修复。locator 因而同时保留早期上下文忽略、后期目标漂移与过早提交等假设，再由 MI 逐候选消歧。

1. **Locator 候选。** 输出 5 个候选：step 6 `context_ignorance` (0.92)、step 18 `context_ignorance` (0.88)、step 46 `context_ignorance` (0.86)、step 24 `goal_drift` (0.684)、step 63 `early_commitment` (0.66)。所有 step 均存在于原 JSONL，未把最终测试失败当根因。
2. **候选 step 6 的 skills。** 独立查询完整包含 issue、step 6、`context_ignorance`、原 locator reason、grep action 与原 observation。确定性 4096 维编码加 FAISS `IndexFlatIP` 得到：`skill_002_rst_header_rows_parameter_fix` (0.210465)、`skill_005_detect_shortcut_reasoning_via_entropy` (0.199789)、`skill_004_detect_overconfident_hallucination_in_static_assignment` (0.174509)。Top-1 来自异领域且只在“按 traceback 核对真正实现位置”这一分析流程上相似；Top-2 提醒关键词搜索可能形成 shortcut；Top-3 提醒未核对库内部异常边界就提交简单处理会形成幻觉。CA 读取适用场景、步骤、成功判据与 gotchas，只抽取可迁移诊断原则，不能照搬 RST 或版本赋值的具体修复。这也如实暴露了当前未冻结小库的检索噪声，正式效果必须等完整训练库冻结后评估。
3. **逐候选 MI 卡。** step 6 的类型与场景选择 CI-01/PMS，适用分 2.0，运行 logits 与 attention；step 18/46 选择 CI-03；step 24 选择 GD-02；step 63 选择 EC-01。方法分配分别写入 `mi_doc_ids=[CI-01,CI-03,CI-03,GD-02,EC-01]`。
4. **真实 MI 指标。** step 6 的 top-20 entropy 为 2.3808，归一化熵 0.7947，top-1 0.3180、top-5 0.6910，来源为 `served_model_topk_logprobs`；目标 attention 0.5251、最近工具 observation attention 0.3435，来源为 `direct_attention_hook`。作为对照，step 24 的 hidden norms 为 layer 8/16/24 = 2.0667/2.7775/3.4265、anomaly 0.2881，并配合 attention；这些值从未在候选间复制。
5. **按卡解释与根因选择。** CI-01 要求结合概率不确定性与目标/局部上下文注意分配解释“模型是否在未充分利用关键 traceback 时推进”。CA 给 step 6 的 MI confidence 0.85，结合 locator 0.92 得 (0.6\times0.85+0.4\times0.92=0.878)，高于 step 18 的 0.862、step 46 的 0.794、step 24 的 0.7836 和 step 63 的 0.774，故选择 step 6，而不是把后期报错当根因。
6. **单根因 feedback 与 rewind。** feedback 要求停止围绕 `adapters.py` 搜索，沿 traceback 检查 `requests/models.py` 的 response-content consumption，在正确异常边界将底层 socket 异常转换为 Requests 的 `ConnectionError`，并用针对性测试验证。Act 从 step 6 前 clean prefix 重做，round 1 用时 476.4 秒并通过官方 instance image；整条记录 `final_success=true`。

该例还说明论文报告必须同时保留 locator 候选、每候选 Top-3、doc 选择、probe 来源、候选分数、feedback、replay 路径与外部验证结果。仅保留“最终成功”不足以证明成功来自 MI 根因分析。

## 3.8 L1 成功经验的提炼

只有 formal L1 恢复结果通过外部验证后，才允许形成经验候选。经验提炼删除 task ID、仓库绝对路径、具体补丁文本和测试答案，保留可迁移的状态条件、失败信号、机制解释、纠正动作和验证准则。近重复经验合并，互相冲突的经验保留适用边界；所有条目记录来源训练 ID 和验证状态。

训练结束后得到冻结的 \(\mathcal K_{L1}\)。L2 使用它作为外部监控知识库，L3 使用它生成 case 前系统提示。任何测试 case 的成败都不能回写 \(\mathcal K_{L1}\)。因此 L2/L3 必须等同数据集 formal L1 的训练经验冻结后才能启动。

## 3.9 正式 L2：双阈值自适应实时 MI 监控与当前步骤重做

L2 不使用错误定位器。起初只在第 5、10、15…个已执行 action 后测量真实 MI/风险指标；任一指标越过按模型、数据集及执行阶段冻结的阈值 1 后，本 case 从该点起逐步监控。任一指标越过更严格的阈值 2 时，MI 和冻结 skills 只分析**当前 action/observation**，把纠正信息传给 Act Agent，替换并重做该一步，然后继续执行。两级阈值仅由 train/dev 冻结，不根据 held-out test 调整。工具非零退出码本身不绕过阈值直接触发定位或历史回放。

### 算法 2：正式 L2

```text
Input: case x, frozen skills S, MI docs D, phase-aware thresholds γ1 < γ2
1: start Act Agent
2: mode ← sparse; interventions ← 0
3: for each executed action t:
4:     if mode=sparse and t mod 5 ≠ 0: continue without probing
5:     risk ← RealMIProbeAndCalibratedRisk(current action, observation)
6:     if risk crosses γ1: mode ← dense
7:     if risk does not cross γ2 or interventions=10: continue
8:     evidence ← MI(current step) + RetrieveFrozenSkills(current step)
9:     if evidence incomplete: record warning; continue
10:    save current-step continuation; restore clean state before action t
11:    inject current-step feedback; generate and execute ONE replacement action
12:    if replacement not executed: restore original step; else continue from replacement
13:    interventions ← interventions + 1
14: return OfficialExternalValidate(final case result)
```

L2 恢复当前动作前状态仅用于替换同一个 action，不搜索/回放更早步骤。`current_step_reexecution_success` 只证明替代动作已执行，不代表 issue resolved；最终成功仍以官方验证为准。现行协议详见 `L2_adaptive_current_step_20260921.md`。2026-09-17 的窗口定位器版 L2 结果保留原版本名，不能继承为本算法结果。

## 3.10 正式 L3：case 前选择性经验系统提示注入

L3 不做逐步 CA 监控。每个 case 开始前，检索与该 case 适用场景匹配的冻结 L1 成功经验，并将经去标识化、预算受限的原则直接注入 Act Agent 的系统提示词：

\[
p_x=\operatorname{ComposeSystemPrompt}
(p_0,\operatorname{Select}(\mathcal K_{L1},x,B_{\mathrm{prompt}})).
\]

选择器必须排除同 task ID，禁止包含 gold patch、具体测试答案和未验证经验。没有可靠匹配时注入空集并保留基础系统提示，不强行加入无关经验。case 开始后提示冻结，测试期间不根据中间结果追加新经验。

### 算法 3：正式 L3

```text
Input: case x, base system prompt p0, frozen L1 experience K_L1
1: candidates ← RetrieveApplicableExperiences(K_L1, x)
2: selected ← FilterVerifiedAndDeidentified(candidates, prompt_budget)
3: selected ← ExcludeSameTaskAndAnswerLeakage(selected, x)
4: p_x ← InjectIntoSystemPrompt(p0, selected)
5: run Act Agent once with p_x
6: return ExternalValidate(final result)
```

L3 测量的是“已验证 L1 经验的预防性提示”效果，不等价于把 memory 作为失败后 CA 的对比证据。

## 3.11 Rewind、replay 与恢复预算

L1 和 post-failure 对比方法使用定位后的历史 rewind。现行 L2 **不使用**历史步 rewind 或 locator ledger；它仅恢复当前 action 前的 workspace、conversation 与工具状态，替换这一个 action。原始及替代动作都计入原总预算。

对 feedback-recovery 实验，最多恢复 3 轮，每轮 Act 预算 500 steps。补丁必须由固定官方 instance image 验证。基础设施错误不消耗语义恢复轮次；能力失败和验证失败才进入方法统计。

AgentTrace、LLM-Judge 和 AdaMAST 都属于需要 rewind 的 feedback-recovery 对比方法。它们共享冻结的原始失败轨迹、既有诊断、fresh workspace、step-level rewind 和同一验证器。续跑只重做 replay/recovery，禁止重新生成原始轨迹或诊断；三者只在 feedback 来源上不同。

## 3.12 实验结果与命名纪律

结果表中的方法名必须使用稳定 machine ID 与论文展示名双重记录。现行 `L2` 仅对应本章 3.9 的无 locator 算法；旧 `formal_l2` 及 `L2-AgentTracer/L2-LLMJudge` 结果保留原版本标识，不得改名为现行 L2。旧存储目录 `mica_l1/mica_l2/mica_l3` 不能据此自动解释为正式层级；只有 manifest 中 `method_contract_version` 和 canonical method ID 匹配时才可进入正式主表。

外部验证器是唯一结果权威。全零结果必须先审计：分母是否闭合、replay 是否真正执行、端点是否收到请求、hook 是否为真实内部证据、结果是否错误读取了旧目录。基础设施未执行产生的 0 不能写作模型能力结果。

## 3.13 实现对应

关键实现包括：

- `mica/evaluation/method_contracts.py`：正式与历史分析方法的命名合同；
- `mica/critical_agent/frozen_skill_retriever.py`：冻结 FAISS cosine Top-3；
- `mica/skills/embedding_service.py`与`scripts/faiss_flat_ip_sidecar.py`：in-process或审计sidecar形式的真实FAISS `IndexFlatIP`，禁止数值fallback；
- `mica/mi_doc_library/selector.py`：按错误类型、当前步骤场景和 doc 触发条件选择 MI 方法；
- `mica/error_locator/multi_candidate_locator.py`：4--6 候选与训练专用 ground truth 输入；
- `scripts/run_ca_rewind_loop.py`：逐候选 MI、根因 feedback 和 rewind，并在每个 case 前后记录真实 serving model root/precision；
- `mica/evaluation/three_layer_scheduler.py`：L2 门控/经验库与 L3 case 前注入合同；
- `mica/evaluation/dual_agent_runner.py`：L2 外部在线观测门；
- `mica/evaluation/workspace_checkpoint.py`：L2 判错后的精确步前 workspace 恢复；
- `scripts/calibrate_l2_entropy_threshold.py`：训练集阈值校准；
- `scripts/run_meta_harness_generator.py`：L1 成功经验冻结；
- `scripts/validate_train_test_isolation.py`：train350/mini-50 隔离协议与零重叠校验；
- 小时级 GPU 进程审计与有界自愈属于部署层，不是正式方法的算法依赖；公开包不包含服务器专用 watchdog。
- `mica/evaluation/training_retry_policy.py`：基于结构化结果字段的GT续训资格与基础设施判定，防止任务文本关键字误路由。

## 3.14 本章小结

正式 MICA 的三层分别回答三个问题：失败后能否通过候选级 MI 根因分析和 rewind 恢复（L1）；执行中能否由熵/环境事件门控的外部 CA 及时重做错误步骤（L2）；能否把经验证的 L1 成功经验在 case 前选择性注入以预防失败（L3）。三者共享训练隔离、冻结工件和外部验证原则，但介入时机与算法合同不同。

---

## 补充说明：历史误命名算法的保留分析实验

在 2026-08-24 勘误前，项目曾把以下三个嵌套 feedback-rewind 算法错误命名为 L1/L2/L3。已有轨迹和结果不删除，继续完成测试集可作为机制分析实验，但论文、代码入口和新结果不得再把它们称为 L1/L2/L3：

| 新分析实验名 | canonical method ID | 旧存储别名 | 实际算法 |
| --- | --- | --- | --- |
| Direct-Feedback Rewind | `analysis_direct_feedback_rewind` | `mica_l1` | 单候选/直接定位反馈后 rewind，不执行正式逐候选 MI 根因流程 |
| MI-Feedback Rewind | `analysis_mi_feedback_rewind` | `mica_l2` | 在 Direct-Feedback Rewind 上增加 MI feedback |
| Memory-MI Rewind | `analysis_memory_feedback_rewind` | `mica_l3` | 在 MI-Feedback Rewind 上增加训练 memory 对比证据 |

这些分析实验仍必须遵守同一 test split、冻结原始轨迹、最多三轮 rewind、外部验证和基础设施不计能力失败的规则。旧目录名只为结果兼容保留，不能用于推断正式算法身份。正式结果必须重新按 `formal_l1/formal_l2/formal_l3` 合同运行；历史分析实验结果不得混入正式 L1/L2/L3 主表。
