"""Unit tests for Skills library: NOPE / UPDATE / ADD logic."""

import json
import pytest
from pathlib import Path

from mica.critical_agent.skill_manager import Skill, SkillManager


@pytest.fixture
def skill_manager(tmp_path):
    return SkillManager(str(tmp_path / "skills"))


def test_add_skill(skill_manager):
    skill_data = {
        "skill_name": "attention_goal_tracking",
        "applicable_error_types": ["goal_drift", "missing_context"],
        "analysis_procedure": "1. Call get_attention_to_goal. 2. Check if score < 0.3.",
        "tool_calls": ["get_attention_to_goal"],
        "success_criteria": "attention_to_goal < 0.3 at the candidate error step",
        "example": "Used on SWE-Bench task where agent lost track of the issue description",
        "paper_references": ["attention_tracker_2024"],
    }
    skill = skill_manager.add(skill_data)

    assert skill.skill_id in skill_manager._skills
    assert skill.version == "1.0"
    assert len(skill.applicable_error_types) == 2

    # Verify files created
    skill_dir = Path(skill_manager.skills_dir) / skill.skill_id
    assert (skill_dir / "skill.json").exists()
    assert (skill_dir / "description.md").exists()


def test_nope_update(skill_manager):
    skill = skill_manager.add({
        "skill_name": "test_skill",
        "applicable_error_types": ["other"],
        "analysis_procedure": "Step 1.",
        "tool_calls": ["get_logits_entropy"],
        "success_criteria": "entropy > 3.0",
    })

    skill_manager.nope(skill.skill_id, "Observed that entropy spikes at step 3 not step 5")

    reloaded = skill_manager.get_skill(skill.skill_id)
    assert len(reloaded.history) == 2  # ADD + NOPE
    assert reloaded.history[-1]["type"] == "NOPE"
    assert reloaded.version == "1.0"  # version unchanged for NOPE


def test_update_skill(skill_manager):
    skill = skill_manager.add({
        "skill_name": "update_test",
        "applicable_error_types": ["hallucination"],
        "analysis_procedure": "Old procedure.",
        "tool_calls": ["get_attention_to_goal"],
        "success_criteria": "Old criteria.",
    })

    skill_manager.update(
        skill.skill_id,
        updated_description="New improved procedure with better thresholds.",
        updated_success_criteria="attention_to_goal < 0.25 (refined from empirical data)",
        change_summary="Refined threshold based on 50 more samples",
    )

    reloaded = skill_manager.get_skill(skill.skill_id)
    assert reloaded.version == "1.1"
    assert reloaded.description == "New improved procedure with better thresholds."
    assert len(reloaded.history) == 2


def test_skills_index_generated(skill_manager):
    skill_manager.add({
        "skill_name": "index_test_skill",
        "applicable_error_types": ["wrong_tool_call"],
        "analysis_procedure": "...",
        "tool_calls": ["get_logits_entropy"],
        "success_criteria": "...",
    })

    index = skill_manager.get_index_content(level=1)
    assert "index_test_skill" in index
    assert "wrong_tool_call" in index


def test_multiple_skills(skill_manager):
    for i in range(3):
        skill_manager.add({
            "skill_name": f"skill_{i}",
            "applicable_error_types": ["other"],
            "analysis_procedure": f"Procedure {i}",
            "tool_calls": [],
            "success_criteria": "...",
        })

    assert len(skill_manager._skills) == 3


def test_nope_on_nonexistent_skill(skill_manager):
    # Should not raise, just log a warning
    skill_manager.nope("nonexistent_id", "some observation")


def test_skill_persistence(tmp_path):
    """Skills persist across SkillManager instances."""
    skills_dir = str(tmp_path / "skills")
    manager1 = SkillManager(skills_dir)
    skill = manager1.add({
        "skill_name": "persistent_skill",
        "applicable_error_types": ["other"],
        "analysis_procedure": "...",
        "tool_calls": [],
        "success_criteria": "...",
    })

    # Create new manager instance pointing to same dir
    manager2 = SkillManager(skills_dir)
    assert skill.skill_id in manager2._skills
    assert manager2.get_skill(skill.skill_id).name == "persistent_skill"
