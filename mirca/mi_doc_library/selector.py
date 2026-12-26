"""MI Doc Library selector — chooses best Skill Docs given error_type and context."""
from __future__ import annotations

import logging
import os
import re
import string
from typing import Any

from .loader import MIDocCard, load_all_cards

logger = logging.getLogger("mirca.mi_doc_library.selector")

# ── Canonical error types with short descriptions for LLM classifier ──────────
_ERROR_TYPE_DESCRIPTIONS: dict[str, str] = {
    "early_commitment":            "模型在早期就锁定了错误方向/修改方案，无法纠正（如识别到某个文件/函数就直接修改，忽略了观测中的真实错误位置）",
    "overconfident_hallucination": "模型以极高置信度生成了错误内容（错误的文件名、函数名、不存在的API），输出看似合理但实际是幻觉",
    "context_ignorance":           "模型忽略了关键的上下文信息（没有读取/查看相关文件、代码片段、错误信息），直接凭印象操作",
    "goal_drift":                  "模型偏离了原始任务目标（不完整的修复、只修改了测试而非源码、执行了无关操作），未能解决原始 issue",
    "attention_sink":              "模型注意力集中在无关的 sink token 上（如特殊符号、分隔符），导致对任务关键信息的注意力不足",
    "representation_collapse":     "模型陷入重复循环（重复执行相同操作、在相同文件上来回修改、输出退化），无法跳出错误模式",
    "shortcut_reasoning":          "模型使用了表面特征或捷径推理（通过关键词匹配定位错误而非语义理解、修改了错误的文件/函数位置）",
    "cot_unfaithfulness":          "模型的推理过程（think块/CoT）与实际输出不一致，或推理看似正确但产生了错误的行动",
    "knowledge_boundary_exceeded": "模型尝试使用超出其知识边界的API/库/配置（使用了不存在的参数、错误的函数签名），属于知识幻觉",
    "copy_suppression_failure":    "模型的 copy suppression 机制失效，错误地复制了上下文中出现的标识符（函数名、变量名）而非生成正确内容",
    "tool_planning_inconsistency": "模型的工具调用计划与其推理不一致（计划了A但执行了B，或工具序列不合逻辑）",
}


class _LenientFormatter(string.Formatter):
    """Format strings with Python format specs; leave unknown fields as-is."""

    def __init__(self, mapping: dict[str, Any]) -> None:
        self._mapping = mapping

    def get_value(self, key, args, kwargs):  # type: ignore[override]
        if isinstance(key, str):
            return self._mapping.get(key, "{" + key + "}")
        return super().get_value(key, args, kwargs)

    def format_field(self, value, format_spec):  # type: ignore[override]
        if isinstance(value, str) and value.startswith("{"):
            return value  # unexpanded placeholder — leave as-is
        try:
            return format(value, format_spec)
        except (TypeError, ValueError):
            return str(value)


def _safe_format(text: str, mapping: dict[str, Any]) -> str:
    """Format text with Python format specs, leaving unknown placeholders intact."""
    try:
        return _LenientFormatter(mapping).format(text)
    except Exception:
        # Fallback: simple substring replacement without format spec support
        for k, v in mapping.items():
            text = text.replace("{" + k + "}", str(v))
        return text

# ── Legacy error_type aliases (old → new canonical type) ──────────────────────
_LEGACY_ALIASES: dict[str, str] = {
    "hallucination":     "overconfident_hallucination",
    "missing_context":   "context_ignorance",
    "repetition_loop":   "representation_collapse",
    "incomplete_plan":   "goal_drift",
    "wrong_file":        "context_ignorance",
    "wrong_tool_call":   "shortcut_reasoning",
    "early_termination": "goal_drift",
    "other":             None,  # type: ignore[assignment]
}

# ── Keyword → error_type inference ────────────────────────────────────────────
_KEYWORD_MAP: list[tuple[str, list[str]]] = [
    ("early_commitment",           ["early commit", "locked early", "over-commit", "premature",
                                    "committed to", "decided to", "incorrect approach",
                                    "incorrect fix", "wrong approach", "applied a fix that",
                                    "applied an incorrect",
                                    # TracerV2 patterns: wrapping/modifying with wrong logic
                                    "to wrap", "incorrectly wrap", "wrapped", "wrapping",
                                    "identified the problematic", "identified.*section",
                                    "identified.*but", "found.*but failed",
                                    "to return an empty", "to return empty",
                                    "return an empty string", "return empty string",
                                    "to return none", "to return null"]),
    ("overconfident_hallucination",["hallucin", "fabricat", "invented", "non-existent", "imagined",
                                    "confident", "overconfident", "incorrectly concluded",
                                    "assumed that", "assumed the bug", "already fixed",
                                    "believed the"]),
    ("context_ignorance",          ["ignore context", "ignored context", "ignored the context",
                                    "missing context", "context not used", "context ignored",
                                    "didn't read", "did not read", "ignoring context",
                                    "without reading", "not read",
                                    # TracerV2 patterns
                                    "only viewed", "only read", "did not view", "failed to read",
                                    "without viewing", "did not look", "failed to look",
                                    "did not check", "without checking", "did not examine",
                                    "did not retrieve", "failed to retrieve",
                                    "did not analyze", "failed to analyze",
                                    "without analyzing", "did not inspect",
                                    "small snippet", "partial view", "only a snippet",
                                    "without the necessary", "without necessary",
                                    "did not use", "did not include", "failed to include",
                                    "assign the result", "result.*back to",
                                    "modified.*to.*return", "changed.*to return",
                                    "unrelated to the bug", "is unrelated to",
                                    "unrelated to", "which is unrelated"]),
    ("goal_drift",                 ["goal drift", "drift", "偏离", "original issue", "objective lost",
                                    "abandoned goal", "gave up", "stopped early", "incomplete plan",
                                    "partial fix",
                                    # TracerV2 patterns
                                    "instead of modifying", "created a new", "created new",
                                    "instead of editing", "instead of fixing",
                                    "did not address", "failed to address",
                                    "focused on", "focused only on",
                                    "attempted to install", "tried to install"]),
    ("attention_sink",             ["attention sink", "sink token", "注意力沉没", "sink"]),
    ("representation_collapse",    ["repeat", "loop", "cycl", "same action", "stuck", "退化",
                                    "collapse", "degenerat",
                                    "corrupting", "corrupted", "restore", "reverted",
                                    "attempted to restore", "broke the"]),
    # shortcut_reasoning 必须在 cot_unfaithfulness 之前，避免泛词 "reasoning" 被误匹配
    ("shortcut_reasoning",         ["shortcut reasoning", "shortcut", "keyword matching",
                                    "surface feature", "heuristic", "词汇", "捷径",
                                    "wrong file", "wrong function",
                                    # TracerV2 patterns
                                    "incorrect file", "wrong location",
                                    "only checks", "only check",
                                    "did not search", "without searching",
                                    "modified the test file", "edited test file",
                                    "incomplete file edit", "incomplete edit",
                                    "incomplete replacement", "edit was truncated",
                                    "truncated or incomplete", "replacement string",
                                    "replaced.*with.*absolute", "relative url",
                                    "prevents.*from", "which prevent"]),
    ("cot_unfaithfulness",         ["unfaithful", "cot", "chain of thought", "reasoning", "think",
                                    "post-hoc", "rationali",
                                    # TracerV2 patterns
                                    "failed to resolve", "failed to identify",
                                    "did not identify", "failed to correct",
                                    "misidentified", "misread", "misinterpreted"]),
]


class MIDocLibrary:
    """In-memory MI Doc Library with error_type-based selection.

    Usage::

        lib = MIDocLibrary()
        docs = lib.select("context_ignorance", max_cost=2)
        probes = lib.get_probes("context_ignorance")
        feedback = lib.render_feedback("CI-01", goal_attention_ratio=0.01)
    """

    def __init__(self, docs_root=None) -> None:
        self._cards: list[MIDocCard] = load_all_cards(docs_root)
        # Build lookup by doc_id
        self._by_id: dict[str, MIDocCard] = {c.doc_id: c for c in self._cards}

    # ── Public API ─────────────────────────────────────────────────────────────

    def select(
        self,
        error_type: str | None,
        max_cost: int = 2,
        max_results: int = 3,
    ) -> list[MIDocCard]:
        """Return best Skill Docs for the given error_type, sorted by compute_cost."""
        canonical = self._canonicalize(error_type)
        if canonical is None:
            # Fallback: return cheapest docs across all types
            return sorted(self._cards, key=lambda c: c.compute_cost)[:max_results]

        matched = [
            c for c in self._cards
            if canonical in c.all_error_types and c.compute_cost <= max_cost
        ]
        matched.sort(key=lambda c: (c.compute_cost, c.doc_id))
        return matched[:max_results]

    @staticmethod
    def _scenario_tokens(text: str) -> set[str]:
        return {
            token for token in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower())
            if token not in {
                "the", "and", "for", "with", "from", "this", "that",
                "error_type", "step", "current", "agent",
            }
        }

    def applicability_score(
        self,
        card: MIDocCard,
        scenario_text: str,
        *,
        step_index: int | None = None,
    ) -> float:
        """Score a doc's recorded trigger conditions against one candidate."""
        query = self._scenario_tokens(scenario_text)
        trigger_text = f"{card.goal}\n{card.trigger_conditions}"
        trigger_tokens = self._scenario_tokens(trigger_text)
        overlap = len(query & trigger_tokens)
        score = float(overlap)

        # MI docs explicitly encode when long-history/cross-step methods are
        # applicable. Honor those thresholds instead of always picking the
        # alphabetically first low-cost doc for an error type.
        if step_index is not None:
            thresholds = [
                int(value)
                for value in re.findall(
                    r"(?:step|步骤|轨迹长度|轨迹步骤数)\s*[>＞]\s*(\d+)",
                    card.trigger_conditions,
                    flags=re.IGNORECASE,
                )
            ]
            if thresholds and any(step_index > threshold for threshold in thresholds):
                score += 3.0
            elif thresholds:
                score -= 2.0
        return score

    def select_for_context(
        self,
        error_type: str | None,
        scenario_text: str,
        *,
        step_index: int | None = None,
        max_cost: int = 2,
        max_results: int = 1,
    ) -> list[MIDocCard]:
        """Choose MI docs by error type *and* their applicability conditions."""
        canonical = self._canonicalize(error_type)
        candidates = [
            card for card in self._cards
            if card.compute_cost <= max_cost
            and (canonical is None or canonical in card.all_error_types)
        ]
        candidates.sort(
            key=lambda card: (
                -self.applicability_score(card, scenario_text, step_index=step_index),
                card.compute_cost,
                card.doc_id,
            )
        )
        return candidates[:max_results]

    def get_probes(
        self,
        error_type: str | None,
        max_cost: int = 2,
    ) -> list[str]:
        """Return deduplicated probe names for the given error_type."""
        docs = self.select(error_type, max_cost=max_cost)
        seen: dict[str, None] = {}
        for doc in docs:
            for p in doc.probes_required:
                seen[p] = None
        return list(seen)

    def get_card(self, doc_id: str) -> MIDocCard | None:
        return self._by_id.get(doc_id)

    def render_feedback(self, doc_id: str, **kwargs: Any) -> str:
        """Fill the feedback template with provided variables.

        Supports Python format specs like {top1_prob:.1%}.
        Unknown placeholders are left as-is (not raised as errors).
        """
        card = self._by_id.get(doc_id)
        if not card or not card.feedback_template:
            return ""
        text = card.feedback_template
        # Strip markdown code fences
        text = re.sub(r"^```\w*\n?", "", text, flags=re.MULTILINE)
        text = re.sub(r"```\s*$", "", text, flags=re.MULTILINE)
        text = text.strip()
        # Use format_map with a lenient mapping that leaves unknown keys intact
        text = _safe_format(text, kwargs)
        return text

    def get_analysis_guide(self, doc_id: str) -> str:
        """Return the full analysis steps text for use in a CA prompt."""
        card = self._by_id.get(doc_id)
        if not card:
            return ""
        parts = []
        if card.goal:
            parts.append(f"## 目标\n{card.goal}")
        if card.trigger_conditions:
            parts.append(f"## 触发条件\n{card.trigger_conditions}")
        if card.analysis_steps:
            parts.append(f"## 分析步骤\n{card.analysis_steps}")
        if card.interpretation_rules:
            parts.append(f"## 解读规则\n{card.interpretation_rules}")
        return "\n\n".join(parts)

    def infer_error_type(
        self,
        reason_text: str,
        llm_client=None,
        model: str | None = None,
    ) -> str | None:
        """Infer canonical error_type from free-text reason.

        Uses LLM classification when llm_client is provided (primary path);
        falls back to keyword matching otherwise.

        Args:
            reason_text:  TracerV2 mistake_reason text.
            llm_client:   openai.OpenAI instance pointing at local vLLM.
            model:        Model name for LLM call (default: from env/config).
        """
        if llm_client is not None:
            result = self._infer_error_type_llm(reason_text, llm_client, model)
            if result:
                return result
            logger.debug("LLM error_type inference returned None, falling back to keywords")
        return self._infer_error_type_keywords(reason_text)

    def _infer_error_type_llm(
        self,
        reason_text: str,
        llm_client,
        model: str | None,
    ) -> str | None:
        """LLM-based error type classifier. Returns canonical type or None on failure."""
        valid_types = list(_ERROR_TYPE_DESCRIPTIONS.keys())
        type_list = "\n".join(
            f"- {etype}: {desc}"
            for etype, desc in _ERROR_TYPE_DESCRIPTIONS.items()
        )
        prompt = (
            f"你是一个代码 Agent 失败模式分析专家。根据下面的失败原因描述，"
            f"判断最符合的错误类型。\n\n"
            f"失败原因：\n{reason_text}\n\n"
            f"可选错误类型（从中选一个，只输出类型名称，不要解释）：\n{type_list}\n\n"
            f"如果都不符合，输出 other。"
        )
        try:
            _no_think = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
            resp = llm_client.chat.completions.create(
                model=model or "Qwen3.6-35B-A3B",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=32,
                temperature=0.0,
                **_no_think,
            )
            raw = (resp.choices[0].message.content or "").strip()
            # Strip any think block leakage
            if "</think>" in raw:
                raw = raw.split("</think>", 1)[-1].strip()
            # Extract first token that matches a valid type
            for token in re.split(r"[\s,\n]+", raw):
                token = token.strip("\"'`").lower()
                if token in valid_types:
                    logger.debug("LLM inferred error_type=%s from reason=%r", token, reason_text[:80])
                    return token
                # Handle partial matches (e.g., model outputs "early_commitment." with period)
                clean = re.sub(r"[^a-z_]", "", token)
                if clean in valid_types:
                    logger.debug("LLM inferred error_type=%s (cleaned) from reason=%r", clean, reason_text[:80])
                    return clean
            logger.debug("LLM output %r not in valid types, falling back", raw[:60])
            return None
        except Exception as e:
            logger.warning("LLM error_type inference failed (%s), falling back to keywords", e)
            return None

    def _infer_error_type_keywords(self, reason_text: str) -> str | None:
        """Keyword-based error type inference (fallback)."""
        lower = reason_text.lower()
        for etype, keywords in _KEYWORD_MAP:
            if any(kw in lower for kw in keywords):
                return etype
        return None

    def summary(self) -> str:
        """Human-readable summary of loaded cards."""
        lines = [f"MIDocLibrary: {len(self._cards)} cards loaded"]
        for card in sorted(self._cards, key=lambda c: c.doc_id):
            lines.append(
                f"  {card.doc_id:8s}  cost={card.compute_cost}  "
                f"types={card.error_types}  probes={card.probes_required}"
            )
        return "\n".join(lines)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _canonicalize(self, error_type: str | None) -> str | None:
        if not error_type:
            return None
        alias = _LEGACY_ALIASES.get(error_type)
        if alias is None and error_type in _LEGACY_ALIASES:
            return None  # "other" maps to None
        return alias if alias else error_type
