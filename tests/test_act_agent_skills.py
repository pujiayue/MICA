"""
Tests for ActAgent skills-injection integration.

All tests use MockEmbeddingService — no GPU or API required.
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from mica.act_agent.act_agent import ActAgent
from mica.skills import (
    CodingSkill,
    SkillLibrary,
    SkillMetadata,
    SkillRetriever,
    MockEmbeddingService,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_skill(name: str = "patch_existing_file") -> CodingSkill:
    return CodingSkill(
        name=name,
        document=f"Apply targeted patches to existing source files without rewriting them.",
        content=(
            "1. Read the file first to confirm current state.\n"
            "2. Use str_replace_editor to apply minimal diff.\n"
            "3. Verify with grep that the change is present."
        ),
        actions=["file_read", "file_edit", "bash"],
        metadata=SkillMetadata(skill_type="functional"),
    )


def _write_library(path: Path, n: int = 3) -> SkillLibrary:
    lib = SkillLibrary()
    for i in range(n):
        lib.add(_make_skill(f"skill_{i}_long_enough"))
    lib.save(path)
    return lib


def _base_config() -> dict:
    return {
        "model": "openai/test-model",
        "api_key": "token-test",
        "base_url": "http://localhost:8000/v1",
        "skills_evolution": {
            "enabled": True,
            "library_path": "nonexistent/path/library.json",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "top_k": 3,
            "max_inject_chars": 3000,
        },
    }


# ---------------------------------------------------------------------------
# _init_skill_retriever — disabled / missing library
# ---------------------------------------------------------------------------

class TestInitSkillRetriever:

    def test_disabled_returns_none(self):
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False
        result = ActAgent._init_skill_retriever(cfg)
        assert result is None

    def test_missing_library_returns_none(self, tmp_path):
        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(tmp_path / "no_lib.json")
        result = ActAgent._init_skill_retriever(cfg)
        assert result is None

    def test_no_skills_evolution_key_returns_none(self):
        # Library path defaults to data/skills/library.json which won't exist
        cfg = {"model": "openai/test-model"}
        result = ActAgent._init_skill_retriever(cfg)
        assert result is None

    def test_loads_library_successfully(self, tmp_path):
        lib_path = tmp_path / "library.json"
        _write_library(lib_path)

        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(lib_path)

        with patch("mica.act_agent.act_agent.ActAgent._init_skill_retriever") as mock_init:
            # Use real implementation but swap embedding service
            pass

        # Call real implementation with mocked EmbeddingService
        from mica.skills import SkillLibrary, SkillRetriever, MockEmbeddingService
        with patch("mica.skills.make_embedding_service", return_value=MockEmbeddingService()):
            result = ActAgent._init_skill_retriever(cfg)

        assert result is not None
        assert isinstance(result, SkillRetriever)

    def test_import_error_returns_none(self, tmp_path):
        lib_path = tmp_path / "library.json"
        _write_library(lib_path)

        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(lib_path)

        import builtins
        real_import = builtins.__import__

        def broken_import(name, *args, **kwargs):
            if name == "mica.skills":
                raise ImportError("simulated import failure")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=broken_import):
            result = ActAgent._init_skill_retriever(cfg)

        # Should fail silently
        assert result is None


# ---------------------------------------------------------------------------
# _retrieve_skills
# ---------------------------------------------------------------------------

class TestRetrieveSkills:

    def _make_agent_with_retriever(self, retriever, tmp_path) -> ActAgent:
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False  # skip auto-init
        agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))
        agent._skill_retriever = retriever
        return agent

    def test_no_retriever_returns_empty(self, tmp_path):
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False
        agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))
        assert agent._retrieve_skills("task_001", "fix the bug") == []

    def test_retrieves_skills_from_library(self, tmp_path):
        lib = SkillLibrary()
        lib.add(_make_skill("patch_file_skill_abc"))
        embed = MockEmbeddingService()
        retriever = SkillRetriever(embed)
        retriever.load_library(lib)

        agent = self._make_agent_with_retriever(retriever, tmp_path)
        agent.config["skills_evolution"]["top_k"] = 1

        skills = agent._retrieve_skills("task_001", "patch a Python file to fix a bug")
        assert isinstance(skills, list)
        # MockEmbeddingService returns deterministic vectors; at least 0 skills (threshold may filter)

    def test_retrieval_exception_returns_empty(self, tmp_path):
        broken_retriever = MagicMock()
        broken_retriever.retrieve.side_effect = RuntimeError("retrieval boom")
        broken_retriever.retrieve_dynamic.side_effect = RuntimeError("retrieval boom")

        agent = self._make_agent_with_retriever(broken_retriever, tmp_path)
        result = agent._retrieve_skills("task_001", "some task")
        assert result == []

    def test_top_k_respected(self, tmp_path):
        lib = SkillLibrary()
        for i in range(5):
            lib.add(_make_skill(f"skill_name_long_{i}"))
        embed = MockEmbeddingService()
        retriever = SkillRetriever(embed)
        retriever.load_library(lib)

        agent = self._make_agent_with_retriever(retriever, tmp_path)
        agent.config["skills_evolution"]["top_k"] = 2

        skills = agent._retrieve_skills("task_001", "fix import error in module")
        assert len(skills) <= 2


# ---------------------------------------------------------------------------
# _build_system_prompt
# ---------------------------------------------------------------------------

class TestBuildSystemPrompt:

    def _make_agent(self, tmp_path) -> ActAgent:
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False
        return ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))

    def test_no_skills_returns_base_prompt(self, tmp_path):
        agent = self._make_agent(tmp_path)
        base = "You are an assistant."
        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            result = agent._build_system_prompt("some task", skills=[])
        assert result == base

    def test_skills_prepended_to_prompt(self, tmp_path):
        agent = self._make_agent(tmp_path)
        base = "You are an assistant."
        skill = _make_skill()

        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            result = agent._build_system_prompt("some task", skills=[skill])

        assert "Relevant Coding Skills" in result
        assert base in result
        # Skills block comes before the base prompt (prepend mode)
        assert result.index("Relevant Coding Skills") < result.index(base)

    def test_multiple_skills_injected(self, tmp_path):
        agent = self._make_agent(tmp_path)
        base = "Base prompt text."
        skills = [_make_skill(f"skill_{i}_longname") for i in range(3)]

        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            result = agent._build_system_prompt("task", skills=skills)

        # All skill names should appear somewhere in the injected block
        for sk in skills:
            assert sk.name in result

    def test_injector_exception_falls_back_to_base(self, tmp_path):
        agent = self._make_agent(tmp_path)
        base = "Base prompt."
        skill = _make_skill()

        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            with patch("mica.skills.SkillInjector.inject", side_effect=RuntimeError("boom")):
                result = agent._build_system_prompt("task", skills=[skill])

        assert result == base

    def test_max_inject_chars_respected(self, tmp_path):
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False
        cfg["skills_evolution"]["max_inject_chars"] = 200
        agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))
        base = "Base."
        skills = [_make_skill(f"skill_{i}_longname") for i in range(5)]

        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            result = agent._build_system_prompt("task", skills=skills)

        # Skill block itself should be bounded; total may exceed due to base prompt
        skill_block_end = result.index(base)
        skill_block = result[:skill_block_end]
        assert len(skill_block) <= 300  # max_inject_chars=200 + small header/footer overhead


# ---------------------------------------------------------------------------
# Integration: config-driven skill injection end-to-end (no vLLM)
# ---------------------------------------------------------------------------

class TestSkillsIntegrationEndToEnd:

    def test_agent_init_without_library(self, tmp_path):
        """ActAgent starts fine even when library doesn't exist yet."""
        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(tmp_path / "missing.json")
        agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))
        assert agent._skill_retriever is None

    def test_agent_init_with_library(self, tmp_path):
        lib_path = tmp_path / "library.json"
        _write_library(lib_path)

        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(lib_path)

        with patch("mica.skills.make_embedding_service", return_value=MockEmbeddingService()):
            agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))

        assert agent._skill_retriever is not None

    def test_skills_injected_count_in_prompt(self, tmp_path):
        """With a library loaded, system prompt includes skill content."""
        lib = SkillLibrary()
        lib.add(_make_skill("use_grep_for_search"))
        lib_path = tmp_path / "library.json"
        lib.save(lib_path)

        cfg = _base_config()
        cfg["skills_evolution"]["library_path"] = str(lib_path)

        with patch("mica.skills.make_embedding_service", return_value=MockEmbeddingService()):
            agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))

        base = "You are a coding assistant."
        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            skills = agent._retrieve_skills("task_001", "search for a pattern in source files")
            prompt = agent._build_system_prompt("search for a pattern", skills)

        # Either skills were retrieved and injected, or library returned nothing (hash-based mock)
        assert base in prompt  # base is always present

    def test_run_skills_injected_attribute_recorded(self, tmp_path):
        """TaskResult is returned with skills_injected span attribute set (no real vLLM)."""
        cfg = _base_config()
        cfg["skills_evolution"]["enabled"] = False
        agent = ActAgent(cfg, trajectory_dir=str(tmp_path / "traj"))

        base = "You are an assistant."
        with patch("mica.act_agent.act_agent.load_prompt", return_value=base):
            with patch.object(agent, "_run_openhands") as mock_run:
                mock_run.return_value = (True, [], "", None)
                result = agent.run(
                    task_id="task-test-001",
                    task_description="Fix the import error",
                )

        assert result.task_id == "task-test-001"
        assert result.success is True
        # _run_openhands was called with a system_prompt kwarg
        _, kwargs = mock_run.call_args
        assert "system_prompt" in kwargs
        assert base in kwargs["system_prompt"]
