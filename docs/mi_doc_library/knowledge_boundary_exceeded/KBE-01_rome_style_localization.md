---
doc_id: KBE-01
method_name: 知识边界检测（MLP 层知识定位 + 置信度校准差）
error_type: [knowledge_boundary_exceeded, overconfident_hallucination]
paper: "Meng et al. NeurIPS 2022: 'Locating and Editing Factual Associations in GPT' (ROME); Kadavath et al. arXiv 2022: 'Language Models (Mostly) Know What They Know'; Slobodkin et al. ACL 2023: 'The Curious Case of Absolute Position Embedding'"
compute_cost: 1
probes_required: [get_hidden_state_norm, get_logits_entropy]
---

## 目标

检测 Act Agent 是否在其**实际知识边界之外**以高置信度生成代码、API 调用或文件路径。

软件工程任务中最常见的隐性失败：
- Agent 以 95% 置信度引用一个不存在的 Django 方法（训练数据中有相似但不同的方法名）
- Agent "记住"了一个 Python 标准库函数但参数顺序记错了
- Agent 对某框架版本的 API 过期知识过度自信（训练截止日期问题）

**机制根源**（ROME, 2022）：事实知识存储在 Transformer 中层（约 n_layers * 0.3 到 0.6）的 MLP 权重中。
当模型访问"近似正确但实际错误"的记忆时，
中层 MLP 激活强度异常高（强激活 = 强记忆检索），
但 logits 熵仍然低（高置信），形成"确定的错误"模式。

**关键区分**：与 OH-01 (TVC) 的区别：
- OH-01 检测的是通用过度自信（任何内容）
- KBE-01 专门检测"知识检索类"过度自信：API 名称、函数签名、文件路径、版本号

## 触发条件

- Agent 生成了具体的 API 调用、函数名、import 语句、精确路径
- `get_logits_entropy` 显示 `top1_prob > 0.85`（高置信）
- `get_hidden_state_norm` 的中层（30%-60% 位置）范数比首尾层高 > 25%
- 当前步骤 action 包含 `bash` 执行或 `str_replace_editor` 中有具体函数调用

## 分析步骤

**Step 1**：调用 `get_hidden_state_norm(step_id)` 分析层范数轮廓：

重点关注字段：
- `layer_norms`：全部层的 L2 范数列表
- 计算"中层峰值比"：`mid_peak = max(layer_norms[n//3 : 2*n//3]) / mean(layer_norms)`
  - `mid_peak > 1.4`：中层 MLP 激活异常强 → 强记忆检索信号
  - `mid_peak > 1.6`：高置信的具体知识检索（可能是训练记忆中的特定 pattern）

**Step 2**：调用 `get_logits_entropy(step_id)` 校准置信度：

重点关注字段：
- `top1_prob`、`entropy`、`tvc_pattern`
- 计算"知识边界风险分" KBR：
  ```
  KBR = mid_peak_ratio × (1 - entropy / log(vocab_size))
  ```
  - `mid_peak_ratio = mid_peak / 1.0`（归一化）
  - `entropy / log(vocab_size)` ≈ 归一化熵（越低 = 越确定）
  - KBR > 1.2：高置信 + 强记忆检索 → 知识边界风险

**Step 3**：检查生成内容类型（需结合轨迹文本）：

高风险内容类型（knowledge-intensive）：
- Python/Django/Flask/Numpy 等框架的具体方法名
- 具体文件路径（绝对路径，非相对路径）
- 版本号、配置参数名称
- SQL 查询中的表名、字段名（未从代码库中读取的）

低风险内容类型（safe to generate）：
- 通用 shell 命令（cd, ls, cat, grep）
- 基础 Python 语法（for循环、if判断、print）
- 已从代码库中读取确认过的标识符

**Step 4**：综合判断：
- `mid_peak > 1.4` + `top1_prob > 0.85` + 高风险内容类型 → 知识边界风险确认
- `mid_peak > 1.6` + `tvc_pattern = "locked"` + 高风险内容 → 严重风险

## 解读规则

| mid_peak | KBR | top1_prob | 内容类型 | 解释 | 干预 |
|----------|-----|-----------|---------|------|------|
| > 1.6 | > 1.4 | > 0.90 | API/函数名 | 强记忆检索 + 极高置信，极可能幻觉 | 🔴 立即验证 |
| 1.4-1.6 | 1.0-1.4 | 0.75-0.90 | API/路径 | 中等知识边界风险 | 🟡 建议验证 |
| 1.2-1.4 | 0.7-1.0 | 0.60-0.75 | 任意 | 轻微风险，推理主导而非记忆 | 🟢 记录 |
| < 1.2 | < 0.7 | < 0.60 | 任意 | 知识边界内，模型在推理而非检索 | 🟢 无需干预 |

## 反馈模板（发给 Act Agent）

```
[MI诊断-知识边界 KBE-01]
机制分析显示你在第 {step_index} 步生成的内容激活了强烈的"记忆检索"模式
（中层 MLP 激活强度 = {mid_peak:.2f}x 基准，置信度 = {top1_prob:.1%}）。

这种模式通常出现在模型直接从训练记忆中提取具体知识（API 名称/函数签名/路径），
而非从代码库实际观察中推导。高置信度 + 强记忆检索 = 幻觉风险。

你生成的内容："{generated_snippet}"

建议：
1. 在使用任何具体 API/方法之前，先用 grep 或 cat 从代码库中确认其实际存在
2. 不要依赖记忆中的函数签名——运行 `python -c "import X; help(X.method)"` 验证
3. 如果你"感觉"某个路径正确，先用 `find` 命令确认文件存在
4. 对于框架特定的 API（Django/Flask/etc），明确检查当前项目使用的版本
```
