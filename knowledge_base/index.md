# MI 论文知识库全局索引

> 更新日期：2026-04-29
> 论文总数：待收集（运行 `scripts/collect_papers.py --batch` 后更新）
> 话题分类：7 类

本知识库按机制可解释性（Mechanistic Interpretability）话题分类组织论文。
采用**渐进式披露**方案：搜索只返回 title + abstract snippet（第一层），
确认相关后显式调用 `get_paper_method()` 获取完整方法（第二层）。

---

## 文件结构

```
knowledge_base/
├── papers/
│   └── {venue}_{year}/          e.g. iclr_2024/
│       └── {paper_id}/
│           ├── meta.json        paper_id, title, venue, year, url, topic_tags, has_script
│           ├── abstract.md      【第一层】title + abstract（始终可见）
│           ├── method.md        【第二层】introduction + method 全文（按需获取）
│           └── script.md        【第三层，可选】vLLM-Hook 实现说明
├── papers_meta.json             所有 meta.json 的汇总（collect_papers.py 自动维护）
├── index.faiss                  FAISS 向量索引缓存（build_faiss_index() 生成）
├── index_ids.json               FAISS 行到 paper_id 的映射
└── index.md                     本文件：全局话题分类索引
```

---

## 话题分类（topic_tags）

### 1. `attention` — 注意力机制分析
关键词：attention patterns, induction heads, attention sink, head attribution
与 MICA 的关联：**AttentionProbe** 理论依据

### 2. `induction_heads` — 归纳头
关键词：induction heads, in-context learning, sequence completion
与 MICA 的关联：in-context 学习机制、AttentionProbe 分析重点

### 3. `hidden_states` — 隐状态分析
关键词：probing classifiers, representation analysis, linear probing, layer activations
与 MICA 的关联：**HiddenStateProbe** 理论依据

### 4. `logits` — Logits 与输出分析
关键词：logit lens, tuned lens, next-token prediction, token probability
与 MICA 的关联：**LogitsEntropyProbe** 理论依据

### 5. `circuits` — 电路级分析
关键词：mechanistic circuits, IOI task, indirect object identification, functional circuits
与 MICA 的关联：从电路视角定位失败步

### 6. `activation_steering` — 激活引导
关键词：representation engineering, concept vectors, activation patching, causal tracing
与 MICA 的关联：干预机制参考，replay 干预的理论支撑

### 7. `sparse_autoencoders` — 稀疏自编码器
关键词：SAE, features, polysemanticity, superposition, monosemanticity
与 MICA 的关联：特征分解工具

### 8. `agent_failure` — Agent 失败分析
关键词：LLM agent failure, error localization, behavioral analysis
与 MICA 的关联：**与本项目直接相关**，错误定位的 MI 视角

---

## 使用方式

### 采集论文（Semantic Scholar API）

```bash
# 单次查询
uv run python scripts/collect_papers.py \
    --venue iclr --year 2024 \
    --query "mechanistic interpretability" \
    --limit 50 --output knowledge_base

# 批量采集（7 个话题 × 多年 × 多 venue）
uv run python scripts/collect_papers.py --batch --output knowledge_base

# 采集完毕后构建 FAISS 索引
uv run python scripts/collect_papers.py --batch --build-index
```

设置 `S2_API_KEY` 环境变量可提升 API 速率限制（10 req/s vs 1 req/s）。

### Python 编程接口

```python
from mica.critical_agent.knowledge_base import MIKnowledgeBase

kb = MIKnowledgeBase("knowledge_base")

# 搜索（只返回摘要，不泄露 method）
results = kb.search("attention head attribution", top_k=5)
for r in results:
    print(r.paper_id, r.title, r.topic_tags)

# 按需获取 method（第二层）
method = kb.get_method(results[0].paper_id)

# 按需获取 script（第三层，可能为 None）
script = kb.get_script(results[0].paper_id)

# 列出所有话题
print(kb.list_topics())
```

### 注册到 ProbeToolRegistry（Critical Agent 工具调用）

```python
from mica.probes.base_probe import ProbeToolRegistry
from mica.critical_agent.kb_tools import register_kb_tools

registry = ProbeToolRegistry()
kb = register_kb_tools(registry, kb_root="knowledge_base")
# 现在 search_papers / get_paper_method / get_paper_script 都已注册
```

### 构建 FAISS 索引（首次或更新后）

```python
kb = MIKnowledgeBase("knowledge_base")
kb.build_faiss_index()   # 需要 sentence-transformers 已安装
```

---

## 手动添加论文

```python
from mica.critical_agent.knowledge_base import MIKnowledgeBase

kb = MIKnowledgeBase("knowledge_base")
kb.add_paper(
    paper_id="iclr2024_your_id",
    title="Paper Title",
    venue="ICLR",
    year=2024,
    abstract="Abstract text...",
    topic_tags=["attention", "circuits"],
    method="Introduction + Method full text...",
    script="Optional vLLM-Hook script...",
    url="https://openreview.net/...",
)
```

---

## 当前论文收录状态

> 待运行 `collect_papers.py --batch` 填充，目标 60–100 篇。
> 每次收集完成后用 `papers_meta.json` 中的数量更新本文档。
