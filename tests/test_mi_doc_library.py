"""Tests for mica.mi_doc_library — loader, selector, and critical_agent integration."""
import json
import pytest
from pathlib import Path
from mica.mi_doc_library import MIDocLibrary, MIDocCard, load_all_cards

_E36_RESULTS = Path(__file__).parent.parent / "data/evaluation/feedback_loop_20260522_022318/results.jsonl"


@pytest.fixture(scope="module")
def lib():
    return MIDocLibrary()


# ── Loader tests ───────────────────────────────────────────────────────────────

class TestLoader:
    def test_loads_all_cards(self, lib):
        assert len(lib._cards) >= 8, "Should load at least 8 core Skill Docs"

    def test_card_fields_populated(self, lib):
        for card in lib._cards:
            assert card.doc_id, f"doc_id missing: {card.source_path}"
            assert card.method_name, f"method_name missing: {card.doc_id}"
            assert card.error_types, f"error_types empty: {card.doc_id}"
            assert card.compute_cost in (1, 2), f"invalid compute_cost: {card.doc_id}"
            assert card.probes_required, f"probes_required empty: {card.doc_id}"

    def test_required_doc_ids_present(self, lib):
        required_ids = {"EC-01", "CI-01", "GD-01", "AS-01", "RC-01", "OH-01", "CF-01", "SR-01"}
        loaded_ids = {c.doc_id for c in lib._cards}
        missing = required_ids - loaded_ids
        assert not missing, f"Missing core Skill Docs: {missing}"

    def test_body_sections_extracted(self, lib):
        ec01 = lib.get_card("EC-01")
        assert ec01 is not None
        assert len(ec01.goal) > 10, "EC-01 goal section should be non-empty"
        assert len(ec01.analysis_steps) > 20, "EC-01 analysis_steps should be non-empty"
        assert len(ec01.feedback_template) > 20, "EC-01 feedback_template should be non-empty"


# ── Selector tests ─────────────────────────────────────────────────────────────

class TestSelector:
    def test_select_returns_sorted_by_cost(self, lib):
        docs = lib.select("context_ignorance", max_cost=2)
        costs = [d.compute_cost for d in docs]
        assert costs == sorted(costs), "Results should be sorted by compute_cost"

    def test_select_respects_max_cost(self, lib):
        docs = lib.select("overconfident_hallucination", max_cost=1)
        for d in docs:
            assert d.compute_cost <= 1

    def test_select_legacy_alias_missing_context(self, lib):
        new_docs = lib.select("context_ignorance")
        legacy_docs = lib.select("missing_context")
        assert [d.doc_id for d in new_docs] == [d.doc_id for d in legacy_docs]

    def test_select_legacy_alias_hallucination(self, lib):
        docs = lib.select("hallucination")
        doc_ids = [d.doc_id for d in docs]
        assert any("OH" in did or "EC" in did or "CI" in did for did in doc_ids)

    def test_select_legacy_alias_repetition_loop(self, lib):
        docs = lib.select("repetition_loop")
        doc_ids = [d.doc_id for d in docs]
        assert "RC-01" in doc_ids

    def test_select_all_eight_types(self, lib):
        types = [
            "early_commitment", "context_ignorance", "goal_drift",
            "attention_sink", "representation_collapse",
            "overconfident_hallucination", "cot_unfaithfulness", "shortcut_reasoning",
        ]
        for etype in types:
            docs = lib.select(etype)
            assert len(docs) >= 1, f"No docs found for error_type={etype}"

    def test_select_none_returns_fallback(self, lib):
        docs = lib.select(None, max_results=3)
        assert len(docs) <= 3

    def test_select_max_results(self, lib):
        docs = lib.select("context_ignorance", max_results=1)
        assert len(docs) == 1

    def test_context_selection_uses_long_history_applicability(self, lib):
        docs = lib.select_for_context(
            "context_ignorance",
            "step_index=28 old irrelevant observation history distracts from the latest observation",
            step_index=28,
            max_results=1,
        )
        assert docs[0].doc_id == "CI-03"

    def test_context_selection_uses_api_knowledge_scenario(self, lib):
        docs = lib.select_for_context(
            "overconfident_hallucination",
            "generated a concrete nonexistent API function import in a bash/edit action",
            step_index=4,
            max_results=1,
        )
        assert docs[0].doc_id == "KBE-01"


# ── get_probes tests ───────────────────────────────────────────────────────────

class TestGetProbes:
    def test_probes_deduped(self, lib):
        probes = lib.get_probes("context_ignorance")
        assert len(probes) == len(set(probes)), "Probes should be deduplicated"

    def test_probes_are_known_names(self, lib):
        known = {"get_logits_entropy", "get_hidden_state_norm", "get_attention_to_goal",
                 "get_logits_entropy_api"}
        for etype in ["early_commitment", "context_ignorance", "overconfident_hallucination"]:
            probes = lib.get_probes(etype)
            for p in probes:
                assert p in known, f"Unknown probe name: {p} (from {etype})"

    def test_probes_all_types_non_empty(self, lib):
        for etype in ["early_commitment", "goal_drift", "attention_sink", "representation_collapse"]:
            probes = lib.get_probes(etype)
            assert probes, f"Empty probes for {etype}"


# ── Keyword inference tests ────────────────────────────────────────────────────

class TestInferErrorType:
    def test_context_ignorance_inference(self, lib):
        assert lib.infer_error_type("agent ignored context and did not read the file") == "context_ignorance"
        assert lib.infer_error_type("ignored the context completely") == "context_ignorance"

    def test_representation_collapse_inference(self, lib):
        assert lib.infer_error_type("agent is stuck in a repeat loop") == "representation_collapse"
        assert lib.infer_error_type("same action cycled 5 times") == "representation_collapse"

    def test_hallucination_inference(self, lib):
        assert lib.infer_error_type("hallucinated a non-existent function") == "overconfident_hallucination"
        assert lib.infer_error_type("agent fabricated an API call") == "overconfident_hallucination"

    def test_goal_drift_inference(self, lib):
        assert lib.infer_error_type("agent drifted away from original issue") == "goal_drift"

    def test_cot_inference(self, lib):
        assert lib.infer_error_type("chain of thought is unfaithful") == "cot_unfaithfulness"

    def test_none_on_no_match(self, lib):
        assert lib.infer_error_type("the sky is blue") is None


# ── render_feedback tests ──────────────────────────────────────────────────────

class TestRenderFeedback:
    def test_render_replaces_variables(self, lib):
        result = lib.render_feedback(
            "OH-01",
            top1_prob=0.95,
            entropy=0.2,
            tvc_pattern="locked",
            content_type="函数名",
        )
        assert "95.0%" in result or "95%" in result
        assert "0.20" in result or "0.2" in result
        assert "[MI诊断-过度自信 OH-01]" in result

    def test_render_missing_doc_returns_empty(self, lib):
        assert lib.render_feedback("NONEXISTENT") == ""

    def test_render_no_vars_returns_template_text(self, lib):
        result = lib.render_feedback("RC-01")
        assert "[MI诊断-表示退化 RC-01]" in result


# ── Critical Agent integration test ───────────────────────────────────────────

class TestCriticalAgentIntegration:
    def test_select_probes_delegates_to_lib(self):
        from unittest.mock import MagicMock, patch
        from mica.critical_agent.critical_agent import CriticalAgent
        config = {"api_key": "test", "base_url": "http://localhost:8000/v1", "model": "test"}
        with patch("mica.critical_agent.critical_agent.OpenAI"):
            with patch("mica.critical_agent.critical_agent.TracerV2Locator"):
                agent = CriticalAgent.__new__(CriticalAgent)
                agent.config = config
                agent._mi_lib = MIDocLibrary()

                registered = {"get_logits_entropy", "get_hidden_state_norm", "get_attention_to_goal"}
                probes = agent._select_probes_by_error_type("context_ignorance", registered)
                assert len(probes) > 0
                for p in probes:
                    assert p in registered

    def test_infer_error_type_delegates_to_lib(self):
        from unittest.mock import patch
        from mica.critical_agent.critical_agent import CriticalAgent
        with patch("mica.critical_agent.critical_agent.OpenAI"):
            with patch("mica.critical_agent.critical_agent.TracerV2Locator"):
                agent = CriticalAgent.__new__(CriticalAgent)
                agent._mi_lib = MIDocLibrary()

                result = agent._infer_error_type_from_reason("agent ignored context and missed the error")
                assert result == "context_ignorance"

    def test_get_mi_analysis_guide_returns_text(self):
        from unittest.mock import patch
        from mica.critical_agent.critical_agent import CriticalAgent
        with patch("mica.critical_agent.critical_agent.OpenAI"):
            with patch("mica.critical_agent.critical_agent.TracerV2Locator"):
                agent = CriticalAgent.__new__(CriticalAgent)
                agent._mi_lib = MIDocLibrary()

                guide = agent._get_mi_analysis_guide("early_commitment")
                assert "EC-01" in guide or "Logit" in guide
                assert "分析步骤" in guide


# ── 2.5.6 集成测试：使用 E36 真实数据验证 MI Doc 库选择逻辑 ─────────────────────

def _load_e36_results():
    """加载 E36 feedback loop 结果（9成功 + 典型失败）。"""
    if not _E36_RESULTS.exists():
        return [], []
    rows = []
    with open(_E36_RESULTS) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    success = [r for r in rows if r.get("final_success")]
    failure = [r for r in rows if not r.get("final_success")]
    # 取10个典型失败（每种 error_type 各1个，多样化）
    seen: set[str] = set()
    diverse_fail = []
    for r in failure:
        et = r.get("error_type", "other")
        if et not in seen:
            diverse_fail.append(r)
            seen.add(et)
        if len(diverse_fail) >= 10:
            break
    return success, diverse_fail


# E36 中出现的旧 error_type
_E36_ERROR_TYPES = [
    "incomplete_plan",  # → goal_drift
    "wrong_tool_call",  # → shortcut_reasoning
    "missing_context",  # → context_ignorance
    "hallucination",    # → overconfident_hallucination
    "wrong_file",       # → context_ignorance
    "other",            # → None（fallback to cheapest docs）
]

# 旧类型 → 预期命中的 probe（至少其中一个）
_EXPECTED_PROBES: dict[str, set[str]] = {
    "incomplete_plan":  {"get_attention_to_goal", "get_hidden_state_norm"},
    "wrong_tool_call":  {"get_hidden_state_norm", "get_attention_to_goal"},
    "missing_context":  {"get_attention_to_goal", "get_logits_entropy", "get_hidden_state_norm"},
    "hallucination":    {"get_logits_entropy"},
    "wrong_file":       {"get_attention_to_goal", "get_logits_entropy", "get_hidden_state_norm"},
    "other":            {"get_logits_entropy", "get_hidden_state_norm", "get_attention_to_goal"},
}

_VALID_PROBE_NAMES = {"get_attention_to_goal", "get_logits_entropy", "get_hidden_state_norm"}


@pytest.mark.skipif(not _E36_RESULTS.exists(), reason="E36 results file not found")
class TestE36Integration:
    """2.5.6 集成测试：用 E36 的 9 个成功 case 和典型失败 case 验证 MI Doc 库选择逻辑。"""

    @pytest.fixture(scope="class")
    def e36_data(self):
        success, failure = _load_e36_results()
        return {"success": success, "failure": failure}

    # ── E36 数据完整性 ──────────────────────────────────────────────────────────

    def test_e36_data_loaded(self, e36_data):
        assert len(e36_data["success"]) == 9, f"E36 应有9个成功 case，实际={len(e36_data['success'])}"
        assert len(e36_data["failure"]) >= 5, f"E36 失败 case 不足5个"

    def test_e36_success_all_have_error_type(self, e36_data):
        for r in e36_data["success"]:
            assert "error_type" in r, f"成功 case 缺少 error_type: {r['task_id']}"
            assert r["error_type"], f"成功 case error_type 为空: {r['task_id']}"

    # ── legacy error_type → select() 非空验证 ──────────────────────────────────

    @pytest.mark.parametrize("error_type", _E36_ERROR_TYPES)
    def test_select_returns_results_for_e36_types(self, lib, error_type):
        docs = lib.select(error_type, max_cost=2, max_results=3)
        # "other" 类型返回 fallback（最便宜的 doc），非空
        assert len(docs) >= 1, f"error_type='{error_type}' 应返回至少1个 Skill Doc，实际返回空"

    @pytest.mark.parametrize("error_type", _E36_ERROR_TYPES)
    def test_selected_docs_have_trigger_conditions(self, lib, error_type):
        docs = lib.select(error_type, max_cost=2)
        for doc in docs:
            assert doc.trigger_conditions, (
                f"doc_id={doc.doc_id} (error_type={error_type}) 的 trigger_conditions 为空"
            )

    @pytest.mark.parametrize("error_type", _E36_ERROR_TYPES)
    def test_selected_probes_are_valid(self, lib, error_type):
        probes = lib.get_probes(error_type, max_cost=2)
        for p in probes:
            assert p in _VALID_PROBE_NAMES, (
                f"error_type='{error_type}' 返回了未知 probe: '{p}'"
            )

    @pytest.mark.parametrize("error_type", [et for et in _E36_ERROR_TYPES if et != "other"])
    def test_probes_cover_expected_tools(self, lib, error_type):
        probes = set(lib.get_probes(error_type, max_cost=2))
        expected = _EXPECTED_PROBES[error_type]
        assert probes & expected, (
            f"error_type='{error_type}' 返回的 probe 与预期不交叉\n"
            f"  实际: {probes}\n  期望至少有一个: {expected}"
        )

    # ── legacy alias 解析 ───────────────────────────────────────────────────────

    def test_legacy_alias_incomplete_plan_maps_to_goal_drift(self, lib):
        docs = lib.select("incomplete_plan")
        doc_types = {t for d in docs for t in d.all_error_types}
        assert "goal_drift" in doc_types, "incomplete_plan 应通过 alias 命中 goal_drift 类型的 doc"

    def test_legacy_alias_wrong_tool_call_maps_to_shortcut(self, lib):
        docs = lib.select("wrong_tool_call")
        doc_types = {t for d in docs for t in d.all_error_types}
        assert "shortcut_reasoning" in doc_types, "wrong_tool_call 应通过 alias 命中 shortcut_reasoning 类型的 doc"

    def test_legacy_alias_hallucination_maps_to_overconfident(self, lib):
        docs = lib.select("hallucination")
        doc_types = {t for d in docs for t in d.all_error_types}
        assert "overconfident_hallucination" in doc_types, "hallucination 应通过 alias 命中 overconfident_hallucination"

    def test_legacy_alias_wrong_file_maps_to_context_ignorance(self, lib):
        docs = lib.select("wrong_file")
        doc_types = {t for d in docs for t in d.all_error_types}
        assert "context_ignorance" in doc_types, "wrong_file 应通过 alias 命中 context_ignorance"

    # ── E36 成功 case：MI Doc 选择不应返回空 ───────────────────────────────────

    def test_success_cases_mi_doc_selection(self, lib, e36_data):
        """9个成功 case 的 error_type 都能从 MI Doc 库获取到有效 Doc。"""
        empty_count = 0
        for r in e36_data["success"]:
            et = r["error_type"]
            docs = lib.select(et, max_cost=2)
            if not docs:
                empty_count += 1
        # 至多允许"other"类型无直接命中（有 fallback 兜底）
        assert empty_count == 0, f"{empty_count} 个成功 case 的 error_type 无法从 MI Doc 库选出任何 doc"

    # ── E36 失败 case：trigger_conditions 内容包含相关关键词 ────────────────────

    def test_failure_cases_trigger_conditions_relevance(self, lib, e36_data):
        """失败 case 选出的 Skill Doc trigger_conditions 应包含与该失败模式相关的词语。"""
        # 每种类型的特征关键词
        relevance: dict[str, list[str]] = {
            "incomplete_plan": ["目标", "偏离", "drift", "goal", "abandoned", "incomplete"],
            "wrong_tool_call": ["shortcut", "捷径", "surface", "heuristic", "文件路径", "关键词"],
            "missing_context": ["上下文", "context", "ignore", "忽略", "missing", "未读"],
            "hallucination":   ["置信", "confident", "hallucin", "top-1", "top1", "概率"],
            "wrong_file":      ["上下文", "context", "ignore", "attention", "忽略"],
        }
        for r in e36_data["failure"]:
            et = r.get("error_type", "other")
            if et not in relevance:
                continue
            docs = lib.select(et, max_cost=2)
            if not docs:
                continue
            combined_text = " ".join(d.trigger_conditions for d in docs).lower()
            keywords = relevance[et]
            matched = any(kw.lower() in combined_text for kw in keywords)
            assert matched, (
                f"task={r['task_id']} error_type={et}: "
                f"trigger_conditions 未包含相关关键词 {keywords}\n"
                f"  实际 trigger_conditions: {combined_text[:200]}"
            )

    # ── compute_cost 过滤 ───────────────────────────────────────────────────────

    def test_compute_cost_filter_max1(self, lib):
        """max_cost=1 时不返回 cost=2 的 doc。"""
        for et in _E36_ERROR_TYPES:
            docs = lib.select(et, max_cost=1)
            for d in docs:
                assert d.compute_cost <= 1, (
                    f"max_cost=1 时不应返回 cost={d.compute_cost} 的 doc {d.doc_id}"
                )

    def test_compute_cost_filter_max2_includes_both(self, lib):
        """max_cost=2 时应能返回 cost=1 和 cost=2 的 doc（如果存在）。"""
        all_costs = set()
        for et in ["context_ignorance", "goal_drift", "overconfident_hallucination"]:
            for d in lib.select(et, max_cost=2):
                all_costs.add(d.compute_cost)
        assert 1 in all_costs and 2 in all_costs, (
            f"max_cost=2 下应同时返回 cost=1 和 cost=2 的 doc，实际 costs={all_costs}"
        )

    # ── infer_error_type 推断 ───────────────────────────────────────────────────

    @pytest.mark.parametrize("reason,expected_type", [
        ("the agent ignored context and didn't read the file", "context_ignorance"),
        ("model was overconfident, hallucinated the function name", "overconfident_hallucination"),
        ("agent drifted from the original goal and gave up the fix", "goal_drift"),
        ("agent used shortcut reasoning, matched wrong file by keyword", "shortcut_reasoning"),
        ("the model stuck in a loop, repeating the same action", "representation_collapse"),
    ])
    def test_infer_error_type_from_reason(self, lib, reason, expected_type):
        inferred = lib.infer_error_type(reason)
        assert inferred == expected_type, (
            f"reason='{reason}'\n  期望={expected_type}，推断={inferred}"
        )

    # ── 摘要：打印实际选择结果（verbose，不阻断测试）──────────────────────────

    def test_print_selection_summary(self, lib, e36_data, capsys):
        """打印 E36 每个 case 的 MI Doc 选择结果摘要（辅助人工验证）。"""
        all_cases = (
            [(r, True) for r in e36_data["success"]] +
            [(r, False) for r in e36_data["failure"]]
        )
        lines = ["", "=== E36 MI Doc 选择摘要 ==="]
        for r, is_success in all_cases:
            et = r.get("error_type", "other")
            docs = lib.select(et, max_cost=2)
            doc_ids = [d.doc_id for d in docs]
            probes = lib.get_probes(et, max_cost=2)
            tag = "✅" if is_success else "❌"
            lines.append(
                f"{tag} {r['task_id'][:30]:30s}  et={et:20s}  "
                f"→ docs={doc_ids}  probes={probes}"
            )
        lines.append("=== 共 {} case ===".format(len(all_cases)))
        print("\n".join(lines))
        # 不断言，只打印
        assert True
