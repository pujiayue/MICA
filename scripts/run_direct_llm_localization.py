"""
run_direct_llm_localization.py — TODO 4.3.1b+c：四条件定位对比

目标：对比四种失败步骤定位方式对 CA→Act 反馈质量的影响：
  - 条件 A（TracerV2）：CriticalAgent 使用结构化 AgentTracer-v2 prompt（本地 Qwen3.6）
  - 条件 B（Direct LLM 弱模型）：本地 Qwen3.6，朴素直白 prompt 直接定位
  - 条件 C（关键词启发式）：CriticalAgent _preliminary_locate 关键词匹配
  - 条件 D（强模型）：用户配置的外部 OpenAI-compatible API，朴素 prompt

实验设计：
  - 使用 data/labeled/train_labeled.jsonl 中标注的失败任务轨迹
  - 评估指标：
      1. 定位步骤准确率（predicted_step == ground_truth_step）
      2. feedback 可操作性分（0-1 综合评分）
      3. mistake_reason 质量（步骤号/文件路径/函数名覆盖率）
  - 输出：四条件对比表 + JSON 结果文件

用法：
  python scripts/run_direct_llm_localization.py --n 20
  python scripts/run_direct_llm_localization.py --n 5 --dry-run
  python scripts/run_direct_llm_localization.py --n 20 --strong-only \\
      --strong-api-key "$MIRCA_STRONG_API_KEY" \\
      --strong-base-url "$MIRCA_STRONG_BASE_URL"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 清除代理，确保直连 localhost
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ---------------------------------------------------------------------------
# DirectLLMLocator — 朴素 prompt 直接定位错误步骤
# ---------------------------------------------------------------------------

DIRECT_LLM_SYSTEM = (
    "You are a helpful assistant that reviews agent execution logs.\n"
    "Your job is to identify the single step where the agent made a critical error "
    "that caused the task to fail.\n\n"
    "Output a JSON object with these fields:\n"
    '- "error_step": (integer) the step number where the critical error occurred\n'
    '- "reason": (string) a brief explanation of what went wrong at that step\n\n'
    "Output only valid JSON, nothing else."
)

# v2: 区分根因步 vs 症状步，加入 chain-of-thought
DIRECT_LLM_SYSTEM_V2 = """\
You are an expert software engineering agent debugger. Your task is to analyze the \
execution trajectory of a coding agent that FAILED to fix a software bug, and identify \
the ROOT CAUSE step — the earliest step where the agent made a wrong decision that \
ultimately led to failure.

CRITICAL DISTINCTION — root cause vs symptom:
- ROOT CAUSE: the step where the agent FIRST committed to a wrong approach \
(e.g., edited the wrong file, formed an incorrect hypothesis, ignored a key error message).
- SYMPTOM: a later step where the failure becomes visible (e.g., tests fail, \
exception thrown). Do NOT pick the symptom step.

Signs of a root cause step:
1. Agent modifies the WRONG file or function when a different one needed changing.
2. Agent forms an incorrect hypothesis and acts on it without verifying.
3. Agent ignores or misreads a critical error message that pointed to the real issue.
4. Agent makes an irreversible change that forecloses the correct path.
5. Agent skips a necessary diagnostic step and proceeds with a wrong assumption.

Output ONLY a JSON object (no markdown, no explanation outside JSON):
{"error_step": <integer step number>, "reason": "<what the agent did wrong at that step and why it caused the downstream failure>"}
"""

DIRECT_LLM_USER_V2_TEMPLATE = """\
Software Task: {task}

The agent failed to complete this task. Here is the full execution trajectory:

{steps_text}

STEP-BY-STEP ANALYSIS:
1. What is the correct approach to fix this bug? (think briefly)
2. At which step did the agent FIRST deviate from the correct approach?
3. That step is the root cause.

Output only JSON: {{"error_step": <N>, "reason": "<concise explanation>"}}\
"""


def _format_steps_plain(steps, max_chars: int = 90_000) -> str:
    """将轨迹步骤格式化为有总预算的普通文本，供 Direct LLM 使用。

    Verified 的原始 OpenHands 轨迹可能有 300--500 步。旧实现固定保留每步
    900 字符，定位 prompt 因而可超过 30 万字符并触发 32K context error，
    随后 locator 会错误回退到最后一步。这里保留每个步骤及其编号，但根据
    轨迹长度动态压缩 action/result，使 prompt 稳定留在模型上下文以内。
    """
    if not steps:
        return ""
    # Account for the labels/newlines emitted for every step.  The remainder is
    # split 2:1 between action and observation, which preserves the decision
    # more strongly than often-verbose command output.
    payload_per_step = max(24, max_chars // len(steps) - 48)
    action_limit = min(600, max(16, payload_per_step * 2 // 3))
    obs_limit = min(300, max(8, payload_per_step - action_limit))
    lines = []
    for s in steps:
        action_text = (s.action_content or "").strip()[:action_limit]
        obs_text = (s.observation or "").strip()[:obs_limit]
        lines.append(f"Step {s.step_index} ({s.action_type}):")
        lines.append(f"  Action: {action_text}")
        if obs_text:
            lines.append(f"  Result: {obs_text}")
    formatted = "\n".join(lines)
    # Labels with unusually long action_type names can slightly exceed the
    # estimate.  Preserve both the beginning and end instead of silently losing
    # the final test/failure evidence.
    if len(formatted) > max_chars:
        half = (max_chars - 80) // 2
        formatted = (
            formatted[:half]
            + "\n... [middle of trajectory compacted to fit locator context] ...\n"
            + formatted[-half:]
        )
    return formatted


def _parse_direct_json(raw: str) -> dict[str, Any]:
    """解析 Direct LLM 返回的 JSON，容忍 <think> 块和 markdown fence。"""
    raw = raw.strip()
    # 去除 <think>...</think>
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[-1].strip()

    # 直接解析
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # markdown code fence
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # 裸 {...}
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    return {}


@dataclass
class DirectAttribution:
    error_step_index: int    # 1-based step index
    error_step_id: str       # UUID
    reason: str              # 定位原因
    raw_output: str = ""     # 原始 LLM 输出（解析失败时保留）


class DirectLLMLocator:
    """
    朴素 LLM 定位器：使用简单直白的 prompt 直接判断哪步出错。

    与 TracerV2Locator 的区别：
    - 不使用 AgentTracer-v2 的角色/历史格式
    - 不使用 "Who & When" 协议
    - prompt 简单直白，更接近普通用户对 LLM 的使用方式
    - 可对接本地 Qwen3.6（弱模型）或外部 GPT-5.5（强模型）
    """

    def __init__(self, config: dict[str, Any], prompt_version: int = 1):
        import httpx
        from openai import OpenAI

        self.config = config
        self._prompt_version = prompt_version
        # trust_env=False：跳过 SOCKS 代理，直连（本地或外部 API 均适用）
        self._client = OpenAI(
            api_key=config.get("api_key", "local-placeholder"),
            base_url=config.get("base_url", "http://localhost:8000/v1"),
            http_client=httpx.Client(trust_env=False),
        )
        self._model = config.get("model", "Qwen3.6-35B-A3B")
        # 本地 Qwen3.6 需要关闭 thinking；外部 GPT 不需要此参数
        self._is_local = "localhost" in config.get("base_url", "http://localhost:8000/v1")

    def locate(self, meta, steps: list, max_retries: int = 3) -> DirectAttribution:
        """
        给定轨迹元数据和步骤列表，用朴素 prompt 让 LLM 定位错误步骤。
        返回 DirectAttribution；失败时 fallback 到最后一步。
        """
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps.")

        steps_text = _format_steps_plain(steps)
        if self._prompt_version == 2:
            system_content = DIRECT_LLM_SYSTEM_V2
            user_content = DIRECT_LLM_USER_V2_TEMPLATE.format(
                task=meta.task_description,
                steps_text=steps_text,
            )
        else:
            system_content = DIRECT_LLM_SYSTEM
            user_content = (
                f"Task: {meta.task_description}\n\n"
                f"The agent failed to complete this task. "
                f"Here are all the steps the agent took:\n\n"
                f"{steps_text}\n\n"
                f"Which step contains the critical error that caused the failure? "
                f"Return only a JSON object."
            )
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        # 本地 Qwen3.6 需关闭 thinking；外部 GPT-5.5 不传此参数
        extra = (
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
            if self._is_local else {}
        )

        for attempt in range(1, max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=self.config.get("max_tokens", 512),
                    temperature=0.0,
                    **extra,
                )
                raw = (resp.choices[0].message.content or "").strip()
                data = _parse_direct_json(raw)

                step_idx = data.get("error_step")
                reason = data.get("reason", "")

                if step_idx is not None and reason:
                    step_idx = int(step_idx)
                    step_idx = max(1, min(step_idx, len(steps)))
                    target = next(
                        (s for s in steps if s.step_index == step_idx),
                        steps[step_idx - 1],
                    )
                    return DirectAttribution(
                        error_step_index=step_idx,
                        error_step_id=target.step_id,
                        reason=reason,
                        raw_output=raw,
                    )

                if attempt < max_retries:
                    time.sleep(1)

            except Exception as exc:
                if attempt < max_retries:
                    time.sleep(2)
                else:
                    # 最后一次失败，记录异常信息
                    fallback = steps[-1]
                    return DirectAttribution(
                        error_step_index=fallback.step_index,
                        error_step_id=fallback.step_id,
                        reason=f"Direct LLM failed: {exc}",
                        raw_output="",
                    )

        # fallback：所有重试均返回不完整 JSON
        fallback = steps[-1]
        return DirectAttribution(
            error_step_index=fallback.step_index,
            error_step_id=fallback.step_id,
            reason="Direct LLM returned incomplete response; falling back to last step.",
            raw_output="",
        )


# ---------------------------------------------------------------------------
# 评估 helpers（与 run_tracerv2_ablation.py 保持一致）
# ---------------------------------------------------------------------------

def _score_mistake_reason(reason: str) -> dict:
    """对定位原因文本打分（0/1 检测指标）。"""
    r = reason.lower()
    return {
        "has_step_number": bool(re.search(r"step\s*\d+", r)),
        "has_file_path": bool(re.search(r"\w+\.\w+|/\w+", reason)),
        "has_function_name": bool(re.search(r"\w+\(\)|def \w+|function\s+\w+", r)),
        "has_specific_action": bool(re.search(
            r"should (have |)edit|should (have |)modify|should (have |)fix|"
            r"instead of|rather than|correct approach", r
        )),
        "is_heuristic_placeholder": "[keyword heuristic]" in reason,
        "length": len(reason),
    }


def _score_feedback(feedback: str) -> dict:
    """对 CA 生成的 feedback 文本打分。"""
    f = feedback.lower()
    return {
        "has_at_step_format": bool(re.search(r"at step\s*\d+", f)),
        "has_instead_of": "instead of" in f,
        "has_file_reference": bool(re.search(r"\w+\.py|\w+/\w+\.\w+", feedback)),
        "has_edit_action": bool(re.search(
            r"\bedit\b|\bmodify\b|\bchange\b|\badd\b|\bremove\b|\bfix\b", f
        )),
        "has_because": "because" in f,
        "operationalizability_score": 0,  # 后续填入
        "length": len(feedback),
        "is_thinking_leak": feedback.strip().startswith(
            ("The user", "I need to", "I should", "Let me", "We need to", "The task")
        ),
    }


def _compute_operationalizability(fb_score: dict) -> float:
    """计算 feedback 可操作性综合分（0-1）。"""
    weights = {
        "has_at_step_format": 0.25,
        "has_instead_of":     0.20,
        "has_file_reference": 0.20,
        "has_edit_action":    0.20,
        "has_because":        0.15,
    }
    score = sum(weights[k] for k in weights if fb_score.get(k, False))
    if fb_score.get("is_thinking_leak"):
        score *= 0.2
    return round(score, 3)


# ---------------------------------------------------------------------------
# 数据加载 & CriticalAgent 构造
# ---------------------------------------------------------------------------

def load_labeled_tasks(label_path: Path, n: int, start: int = 0) -> list[dict]:
    """从 train_labeled.jsonl 加载 n 个有 error_step_id 标注的失败任务。"""
    tasks = []
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error_step_id"):
                tasks.append(obj)
    return tasks[start: start + n]


def _build_critical_agent(cfg: dict):
    """构造 CriticalAgent 及其 4 个依赖（参考 run_tracerv2_ablation.py）。"""
    from mirca.critical_agent.critical_agent import CriticalAgent
    from mirca.probes.base_probe import ProbeToolRegistry
    from mirca.critical_agent.skill_manager import SkillManager
    from mirca.critical_agent.knowledge_base import MIKnowledgeBase
    from mirca.critical_agent.contrastive_memory import ContrastiveMemory

    probe_registry = ProbeToolRegistry()
    skill_manager = SkillManager(
        skills_dir=cfg.get("skills_root_dir", "data/skills")
    )
    knowledge_base = MIKnowledgeBase(
        root_dir=(
            cfg.get("knowledge_base", {}).get("root_dir", "knowledge_base")
            if isinstance(cfg.get("knowledge_base"), dict)
            else "knowledge_base"
        )
    )
    contrastive_memory = ContrastiveMemory(
        memory_dir=cfg.get("contrastive_memory_dir", "data/contrastive_memory")
    )
    return CriticalAgent(cfg, probe_registry, skill_manager, knowledge_base, contrastive_memory)


# ---------------------------------------------------------------------------
# 单任务运行：条件 A（TracerV2）/ 条件 C（关键词启发式）
# ---------------------------------------------------------------------------

def run_ca_condition(
    task: dict,
    config: dict,
    use_tracerv2: bool,
    traj_dir: Path,
) -> dict | None:
    """运行 CriticalAgent 分析（条件 A 或条件 C）。"""
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder

    traj_path = _resolve_traj_path(task, traj_dir)
    if traj_path is None:
        print(f"  [skip] {task['task_id']}: trajectory not found")
        return None

    try:
        meta, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: load error: {e}")
        return None

    cfg = {**config, "use_tracerv2": use_tracerv2}
    try:
        ca = _build_critical_agent(cfg)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: CriticalAgent init error: {e}")
        return None

    t0 = time.time()
    try:
        analysis = ca.analyze(str(traj_path))
    except Exception as e:
        print(f"  [error] {task['task_id']}: analyze error: {e}")
        return None
    elapsed = time.time() - t0

    try:
        feedback = ca.generate_act_feedback(str(traj_path), analysis)
    except Exception as e:
        feedback = f"[feedback generation error: {e}]"

    mistake_reason = analysis.tracer_mistake_reason or ""
    mr_score = _score_mistake_reason(mistake_reason)
    fb_score = _score_feedback(feedback)
    fb_score["operationalizability_score"] = _compute_operationalizability(fb_score)

    predicted_step = analysis.predicted_step_id or ""
    gt_step = task.get("error_step_id", "")
    step_correct = (predicted_step == gt_step) if (predicted_step and gt_step) else None

    return {
        "task_id": task["task_id"],
        "condition": "tracerv2" if use_tracerv2 else "heuristic",
        "mistake_reason": mistake_reason[:300],
        "feedback_snippet": feedback[:300],
        "mistake_reason_score": mr_score,
        "feedback_score": fb_score,
        "predicted_step_id": predicted_step,
        "ground_truth_step_id": gt_step,
        "step_correct": step_correct,
        "elapsed_s": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# 单任务运行：条件 B（Direct LLM）
# ---------------------------------------------------------------------------

def run_direct_llm_condition(
    task: dict,
    config: dict,
    traj_dir: Path,
    prompt_version: int = 1,
) -> dict | None:
    """运行 Direct LLM 定位（条件 B），不经过 CriticalAgent。"""
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder

    traj_path = _resolve_traj_path(task, traj_dir)
    if traj_path is None:
        print(f"  [skip] {task['task_id']}: trajectory not found")
        return None

    try:
        meta, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: load error: {e}")
        return None

    # Direct LLM locator 使用与 critical_agent 相同的 LLM 配置
    locator_cfg = {
        "model": config.get("model", "Qwen3.6-35B-A3B"),
        "base_url": config.get("base_url", "http://localhost:8000/v1"),
        "api_key": config.get("api_key", "local-placeholder"),
        "max_tokens": 768,
    }
    locator = DirectLLMLocator(locator_cfg, prompt_version=prompt_version)

    t0 = time.time()
    try:
        attribution = locator.locate(meta, steps)
    except Exception as e:
        print(f"  [error] {task['task_id']}: direct LLM locate error: {e}")
        return None
    elapsed = time.time() - t0

    reason = attribution.reason
    mr_score = _score_mistake_reason(reason)

    # Direct LLM 不生成 CA feedback；feedback_score 用 reason 本身评估
    # 这里 feedback_snippet 置为空字符串，可操作性分从 reason 计算
    fb_score = _score_feedback(reason)  # 用 reason 替代 feedback 计算可操作性
    fb_score["operationalizability_score"] = _compute_operationalizability(fb_score)

    predicted_step_id = attribution.error_step_id
    gt_step = task.get("error_step_id", "")
    step_correct = (predicted_step_id == gt_step) if (predicted_step_id and gt_step) else None

    return {
        "task_id": task["task_id"],
        "condition": f"direct_llm_v{prompt_version}",
        "mistake_reason": reason[:400],
        "feedback_snippet": "",   # Direct LLM 无 CA feedback
        "mistake_reason_score": mr_score,
        "feedback_score": fb_score,
        "predicted_step_id": predicted_step_id,
        "ground_truth_step_id": gt_step,
        "step_correct": step_correct,
        "elapsed_s": round(elapsed, 1),
    }


def run_strong_model_condition(
    task: dict,
    strong_cfg: dict,
    traj_dir: Path,
) -> dict | None:
    """运行强模型（GPT-5.5）直接定位（条件 D）。"""
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder

    traj_path = _resolve_traj_path(task, traj_dir)
    if traj_path is None:
        print(f"  [skip] {task['task_id']}: trajectory not found")
        return None

    try:
        meta, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: load error: {e}")
        return None

    locator = DirectLLMLocator(strong_cfg)

    t0 = time.time()
    try:
        attribution = locator.locate(meta, steps)
    except Exception as e:
        print(f"  [error] {task['task_id']}: strong model locate error: {e}")
        return None
    elapsed = time.time() - t0

    reason = attribution.reason
    mr_score = _score_mistake_reason(reason)
    fb_score = _score_feedback(reason)
    fb_score["operationalizability_score"] = _compute_operationalizability(fb_score)

    predicted_step_id = attribution.error_step_id
    gt_step = task.get("error_step_id", "")
    step_correct = (predicted_step_id == gt_step) if (predicted_step_id and gt_step) else None

    return {
        "task_id": task["task_id"],
        "condition": "strong_model",
        "model": strong_cfg.get("model", "gpt-5.5"),
        "mistake_reason": reason[:300],
        "feedback_snippet": "",
        "mistake_reason_score": mr_score,
        "feedback_score": fb_score,
        "predicted_step_id": predicted_step_id,
        "ground_truth_step_id": gt_step,
        "step_correct": step_correct,
        "elapsed_s": round(elapsed, 1),
    }


def _resolve_traj_path(task: dict, traj_dir: Path) -> Path | None:
    """从 task dict 或 traj_dir 目录下找轨迹文件。"""
    raw_path = task.get("trajectory_path", "")
    traj_path = Path(raw_path) if raw_path else Path("__nonexistent__")
    if traj_path.is_file():
        return traj_path

    candidates = list(traj_dir.glob(f"{task['task_id']}_*.jsonl"))
    if candidates:
        return candidates[0]
    return None


# ---------------------------------------------------------------------------
# 打印三条件对比表
# ---------------------------------------------------------------------------

def print_comparison(
    tracerv2_results: list[dict],
    direct_llm_results: list[dict],
    heuristic_results: list[dict],
    strong_model_results: list[dict],
) -> None:
    """打印四条件对比表。"""

    def avg(results, key, subkey=None):
        vals = []
        for r in results:
            v = r.get(key, {}).get(subkey) if subkey else r.get(key)
            if v is not None:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
        return round(sum(vals) / len(vals), 3) if vals else None

    def pct(results, key, subkey=None):
        vals = []
        for r in results:
            v = r.get(key, {}).get(subkey) if subkey else r.get(key)
            if isinstance(v, bool):
                vals.append(1 if v else 0)
        return round(sum(vals) / len(vals) * 100, 1) if vals else None

    strong_model_name = (
        strong_model_results[0].get("model", "GPT-5.5") if strong_model_results else "GPT-5.5"
    )

    print(f"\n{'='*98}")
    print(f"四条件定位对比结果  (A=TracerV2 n={len(tracerv2_results)}, "
          f"B=Direct-Qwen n={len(direct_llm_results)}, "
          f"C=关键词 n={len(heuristic_results)}, "
          f"D={strong_model_name} n={len(strong_model_results)})")
    print(f"{'='*98}")
    print(f"{'指标':<42} {'A TracerV2':>12} {'B Direct-Q':>12} {'C 关键词':>10} {'D GPT-5.5':>12}")
    print(f"{'-'*98}")

    metrics = [
        ("定位步骤准确率 %",             "step_correct",          None,                        True),
        ("平均耗时 (s)",                 "elapsed_s",             None,                        False),
        ("reason/feedback 可操作性分",   "feedback_score",        "operationalizability_score", False),
        ("At step N 格式 %",            "feedback_score",        "has_at_step_format",         True),
        ("包含文件引用 %",               "feedback_score",        "has_file_reference",         True),
        ("包含 instead of %",           "feedback_score",        "has_instead_of",             True),
        ("thinking 泄漏 %",             "feedback_score",        "is_thinking_leak",           True),
        ("reason: 含步骤号 %",          "mistake_reason_score",  "has_step_number",            True),
        ("reason: 含文件路径 %",        "mistake_reason_score",  "has_file_path",              True),
        ("reason: 含函数名 %",          "mistake_reason_score",  "has_function_name",          True),
        ("reason 平均长度 (chars)",     "mistake_reason_score",  "length",                     False),
    ]

    for label, key, subkey, is_pct in metrics:
        if is_pct:
            tv2_v = pct(tracerv2_results, key, subkey)
            dir_v = pct(direct_llm_results, key, subkey)
            heu_v = pct(heuristic_results, key, subkey)
            str_v = pct(strong_model_results, key, subkey)
            fmt = lambda v: f"{v}%" if v is not None else "N/A"
        else:
            tv2_v = avg(tracerv2_results, key, subkey)
            dir_v = avg(direct_llm_results, key, subkey)
            heu_v = avg(heuristic_results, key, subkey)
            str_v = avg(strong_model_results, key, subkey)
            fmt = lambda v: str(v) if v is not None else "N/A"

        print(f"  {label:<40} {fmt(tv2_v):>12} {fmt(dir_v):>12} {fmt(heu_v):>10} {fmt(str_v):>12}")

    print(f"{'='*98}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _print_prompt_comparison(v1_results: list[dict], v2_results: list[dict]) -> None:
    """打印 v1 vs v2 prompt 对比表。"""
    def pct(results, key, subkey=None):
        vals = [r[key][subkey] if subkey else r[key] for r in results
                if (r[key][subkey] if subkey else r[key]) is not None]
        return sum(vals) / len(vals) * 100 if vals else 0.0

    def avg(results, key, subkey=None):
        vals = [r[key][subkey] if subkey else r[key] for r in results
                if (r[key][subkey] if subkey else r[key]) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n{'='*65}")
    print(f"Direct LLM Prompt 版本对比  (v1 n={len(v1_results)}, v2 n={len(v2_results)})")
    print(f"{'='*65}")
    print(f"  {'指标':<40} {'v1':>7} {'v2':>7} {'Δ':>7}")
    print(f"  {'-'*61}")

    metrics = [
        ("定位步骤准确率 %",  "step_correct",         None,       True),
        ("可操作性分 (0-1)",  "feedback_score",        "operationalizability_score", False),
        ("含步骤号 %",        "mistake_reason_score",  "has_step_number",   True),
        ("含文件路径 %",      "mistake_reason_score",  "has_file_path",     True),
        ("含函数名 %",        "mistake_reason_score",  "has_function_name", True),
        ("reason 平均长度",   "mistake_reason_score",  "length",            False),
        ("平均耗时 (s)",      "elapsed_s",             None,                False),
    ]
    for label, key, subkey, is_pct in metrics:
        fn = pct if is_pct else avg
        v1v = fn(v1_results, key, subkey)
        v2v = fn(v2_results, key, subkey)
        fmt = ".1f" if is_pct else ".3f" if not is_pct and key not in ("elapsed_s", "mistake_reason_score") else ".1f"
        if key == "mistake_reason_score" and subkey == "length":
            fmt = ".0f"
        print(f"  {label:<40} {v1v:>7{fmt}} {v2v:>7{fmt}} {v2v-v1v:>+7{fmt}}")

    print(f"  {'='*61}")

    # per-task 对比
    v1_map = {r["task_id"]: r for r in v1_results}
    v2_map = {r["task_id"]: r for r in v2_results}
    common = set(v1_map) & set(v2_map)
    if common:
        print(f"\n  {'task_id':<35} {'v1 ok':>6} {'v2 ok':>6}")
        print(f"  {'-'*50}")
        for tid in sorted(common):
            r1, r2 = v1_map[tid], v2_map[tid]
            ok1 = "✓" if r1.get("step_correct") else ("✗" if r1.get("step_correct") is False else "?")
            ok2 = "✓" if r2.get("step_correct") else ("✗" if r2.get("step_correct") is False else "?")
            marker = " ←改善" if (not r1.get("step_correct") and r2.get("step_correct")) else \
                     " ←退步" if (r1.get("step_correct") and not r2.get("step_correct")) else ""
            print(f"  {tid:<35} {ok1:>6} {ok2:>6}{marker}")
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="四条件定位对比: TracerV2 / Direct-Qwen / 关键词 / GPT-5.5")
    p.add_argument("--n", type=int, default=20, help="任务数量（默认: 20）")
    p.add_argument("--start", type=int, default=0, help="标注文件中的起始偏移")
    p.add_argument("--config", default="config.yaml", help="配置文件路径（默认: config.yaml）")
    p.add_argument("--label-path", default="data/labeled/train_labeled.jsonl")
    p.add_argument("--traj-dir", default="data/trajectories/train")
    p.add_argument("--dry-run", action="store_true", help="仅打印任务列表，不运行")
    # 条件选择
    p.add_argument("--tracerv2-only", action="store_true", help="仅运行条件 A")
    p.add_argument("--direct-only",   action="store_true", help="仅运行条件 B（Qwen 弱模型）")
    p.add_argument("--heuristic-only",action="store_true", help="仅运行条件 C")
    p.add_argument("--strong-only",   action="store_true", help="仅运行条件 D（GPT-5.5）")
    p.add_argument("--direct-v2-only", action="store_true", help="仅运行条件 B-v2（优化 prompt）")
    p.add_argument("--direct-prompt-version", type=int, default=1, choices=[1, 2],
                   help="Direct LLM prompt 版本（1=原版朴素，2=根因导向，默认 1）")
    p.add_argument("--compare-prompts", action="store_true",
                   help="同时运行 v1 和 v2 prompt 做对比（仅 Direct LLM 条件）")
    # 强模型配置
    p.add_argument("--strong-model",   default="gpt-5.5",
                   help="条件 D 使用的模型名（默认: gpt-5.5）")
    p.add_argument("--strong-base-url", default=os.environ.get("MIRCA_STRONG_BASE_URL", ""),
                   help="条件 D 的 API base URL")
    p.add_argument("--strong-api-key",
                   default=os.environ.get("MIRCA_STRONG_API_KEY", ""),
                   help="条件 D 的 API key；默认读取 MIRCA_STRONG_API_KEY")
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    import yaml
    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)
    config = {**raw_cfg.get("llm", {}).get("critical_agent", {}), **raw_cfg}
    config.pop("llm", None)

    label_path = Path(args.label_path)
    if not label_path.exists():
        print(f"[error] 标注文件不存在: {label_path}")
        sys.exit(1)

    tasks = load_labeled_tasks(label_path, args.n, args.start)
    print(f"[localization] 加载了 {len(tasks)} 个标注失败任务（start={args.start}, n={args.n}）")

    if args.dry_run:
        for t in tasks:
            print(f"  {t['task_id']}  error_type={t.get('error_type')}  "
                  f"step_id={t.get('error_step_id', '')[:8]}")
        return

    traj_dir = Path(args.traj_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "data/evaluation" / f"direct_llm_loc_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 决定运行哪些条件
    any_filter = (args.tracerv2_only or args.direct_only or args.heuristic_only
                  or args.strong_only or args.direct_v2_only or args.compare_prompts)
    run_tracerv2  = args.tracerv2_only or not any_filter
    run_direct    = args.direct_only or args.compare_prompts or not any_filter
    run_heuristic = args.heuristic_only or not any_filter
    run_strong    = args.strong_only   or not any_filter
    run_direct_v2 = args.direct_v2_only or args.compare_prompts

    if run_strong and (not args.strong_base_url or not args.strong_api_key):
        p.error(
            "strong-model condition requires MIRCA_STRONG_BASE_URL and "
            "MIRCA_STRONG_API_KEY (or the corresponding CLI flags)"
        )

    # 强模型配置
    strong_cfg = {
        "model":    args.strong_model,
        "base_url": args.strong_base_url,
        "api_key":  args.strong_api_key,
        "max_tokens": 512,
    }

    tracerv2_results:     list[dict] = []
    direct_llm_results:   list[dict] = []
    direct_llm_v2_results: list[dict] = []
    heuristic_results:    list[dict] = []
    strong_model_results: list[dict] = []

    # 条件 A: TracerV2
    if run_tracerv2:
        print(f"\n[条件 A] TracerV2 ON (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_ca_condition(task, config, use_tracerv2=True, traj_dir=traj_dir)
            if r:
                tracerv2_results.append(r)
                print(f"ops={r['feedback_score']['operationalizability_score']:.2f}  "
                      f"step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 条件 B: Direct LLM v1（Qwen3.6 弱模型，原版 prompt）
    if run_direct:
        pv = args.direct_prompt_version if not args.compare_prompts else 1
        print(f"\n[条件 B] Direct LLM v{pv} - Qwen3.6 弱模型 (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_direct_llm_condition(task, config, traj_dir=traj_dir, prompt_version=pv)
            if r:
                direct_llm_results.append(r)
                print(f"ops={r['feedback_score']['operationalizability_score']:.2f}  "
                      f"step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 条件 B-v2: Direct LLM v2（根因导向 prompt）
    if run_direct_v2:
        print(f"\n[条件 B-v2] Direct LLM v2 - 根因导向 prompt (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_direct_llm_condition(task, config, traj_dir=traj_dir, prompt_version=2)
            if r:
                direct_llm_v2_results.append(r)
                print(f"ops={r['feedback_score']['operationalizability_score']:.2f}  "
                      f"step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 条件 C: 关键词启发式
    if run_heuristic:
        print(f"\n[条件 C] 关键词启发式 (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_ca_condition(task, config, use_tracerv2=False, traj_dir=traj_dir)
            if r:
                heuristic_results.append(r)
                print(f"ops={r['feedback_score']['operationalizability_score']:.2f}  "
                      f"step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 条件 D: 强模型 GPT-5.5
    if run_strong:
        print(f"\n[条件 D] 强模型 {args.strong_model} (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_strong_model_condition(task, strong_cfg, traj_dir=traj_dir)
            if r:
                strong_model_results.append(r)
                print(f"ops={r['feedback_score']['operationalizability_score']:.2f}  "
                      f"step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 打印 v1 vs v2 对比（如果两者都运行了）
    if direct_llm_results and direct_llm_v2_results:
        _print_prompt_comparison(direct_llm_results, direct_llm_v2_results)

    # 打印四条件对比表
    all_results = [tracerv2_results, direct_llm_results, heuristic_results, strong_model_results]
    n_nonempty = sum(1 for r in all_results if r)
    if n_nonempty >= 2:
        print_comparison(tracerv2_results, direct_llm_results,
                         heuristic_results, strong_model_results)
    elif n_nonempty == 1 and not direct_llm_v2_results:
        results = next(r for r in all_results if r)
        cond = results[0].get("condition", "unknown")
        print(f"\n[单条件结果] {cond} (n={len(results)})")
        step_acc = [r["step_correct"] for r in results if r["step_correct"] is not None]
        if step_acc:
            print(f"  定位准确率: {sum(step_acc)/len(step_acc)*100:.1f}%")
        ops_vals = [r["feedback_score"]["operationalizability_score"] for r in results]
        if ops_vals:
            print(f"  可操作性分: {sum(ops_vals)/len(ops_vals):.3f}")
    elif direct_llm_v2_results and not direct_llm_results:
        results = direct_llm_v2_results
        step_acc = [r["step_correct"] for r in results if r["step_correct"] is not None]
        ops_vals = [r["feedback_score"]["operationalizability_score"] for r in results]
        print(f"\n[条件 B-v2 结果] (n={len(results)})")
        if step_acc:
            print(f"  定位准确率: {sum(step_acc)/len(step_acc)*100:.1f}%")
        if ops_vals:
            print(f"  可操作性分: {sum(ops_vals)/len(ops_vals):.3f}")

    # 保存 JSON 结果
    result_file = out_dir / "localization_results.json"
    with open(result_file, "w") as f:
        json.dump(
            {
                "generated_at": ts,
                "n_tasks": len(tasks),
                "conditions": {
                    "A_tracerv2":       tracerv2_results,
                    "B_direct_qwen_v1": direct_llm_results,
                    "B_direct_qwen_v2": direct_llm_v2_results,
                    "C_heuristic":      heuristic_results,
                    "D_strong_model":   strong_model_results,
                },
                "strong_model_config": {
                    "model": args.strong_model,
                    "base_url": args.strong_base_url,
                },
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"\n[output] {result_file}")


if __name__ == "__main__":
    main()
