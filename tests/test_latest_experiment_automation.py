from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def test_ca_external_step_analysis_is_read_only_testing_mode() -> None:
    runtime_python = (
        PROJECT / "integrations/openhands-benchmarks/.venv/bin/python"
    )
    if not runtime_python.exists():
        runtime_python = Path(sys.executable)
    code = r'''
from types import SimpleNamespace
from unittest.mock import Mock, patch
from mica.critical_agent.critical_agent import AnalysisResult, CriticalAgent
agent = CriticalAgent.__new__(CriticalAgent)
agent.log_dir = "unused"
agent._infer_error_type_from_reason = Mock(return_value="goal_drift")
expected = AnalysisResult(
    trajectory_id="traj-1", error_step_id="step-7", predicted_step_id="step-7",
    predicted_error_type="goal_drift", mechanism_explanation="mechanism",
    quantitative_evidence=[], confidence=0.9, skill_used=None, skill_decision="ADD",
)
agent._run_analysis_loop = Mock(return_value=expected)
phase = Mock()
phase.__enter__ = Mock(return_value=phase)
phase.__exit__ = Mock(return_value=False)
with patch("mica.critical_agent.critical_agent.TrajectoryRecorder.load",
           return_value=(SimpleNamespace(trajectory_id="traj-1"), [])), \
     patch("mica.critical_agent.critical_agent.PhaseLogger", return_value=phase):
    result = agent.analyze_at_step(
        "trajectory.jsonl", "step-7", "lost the original goal", "other"
    )
call = agent._run_analysis_loop.call_args
assert call.kwargs["training_mode"] is False
assert call.kwargs["ground_truth_step_id"] is None
assert call.kwargs["ground_truth_error_type"] == "goal_drift"
assert result.tracer_mistake_reason == "lost the original goal"
'''
    completed = subprocess.run(
        [str(runtime_python), "-c", code],
        cwd=PROJECT,
        env={**__import__("os").environ, "PYTHONPATH": str(PROJECT)},
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_formal_zero_skill_control_contains_no_skill_directories() -> None:
    zero = PROJECT / "data/skills_frozen/empty_zero_20260808"
    assert not list(zero.glob("skill_*"))


def test_test_time_recovery_cannot_write_contrastive_memory() -> None:
    source = (PROJECT / "scripts/run_ca_rewind_loop.py").read_text()
    assert "if training_mode and feedback_provider is None:" in source
    assert "Test-time recovery must remain read-only across cases" in source


def load_official_module():
    path = PROJECT / "scripts/run_latest_swebench_official_eval.py"
    spec = importlib.util.spec_from_file_location("latest_official_eval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_adaptive_runner_module():
    path = (
        PROJECT
        / "experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py"
    )
    spec = importlib.util.spec_from_file_location("adaptive_taxonomy_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_history_exporter_module():
    path = (
        PROJECT
        / "integrations/swebench_eval_scripts/"
        "export_unresolved_official_history_to_mica_trajectories.py"
    )
    spec = importlib.util.spec_from_file_location("official_history_exporter", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_incremental_evaluator_module():
    path = (
        PROJECT
        / "integrations/swebench_eval_scripts/incremental_eval_completed_cases.py"
    )
    spec = importlib.util.spec_from_file_location("incremental_swe_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_gaia_judge_module():
    path = PROJECT / "scripts/gaia_llm_judge.py"
    spec = importlib.util.spec_from_file_location("gaia_llm_judge_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_gaia_judge_accepts_explicit_noncanonical_boolean_formats() -> None:
    parse = load_gaia_judge_module().parse_json
    assert parse('{"Resolved": "true", "reason": "exact"}')["resolved"] is True
    assert parse('resolved = unresolved')["resolved"] is False
    assert parse('{"verdict": "incorrect", "reason": "mismatch"}')["resolved"] is False


def test_incremental_evaluator_accepts_live_success_and_filters_errors(
    tmp_path: Path,
) -> None:
    module = load_incremental_evaluator_module()
    (tmp_path / "output.critic_attempt_1.jsonl").write_text(
        json.dumps({"instance_id": "case-ok", "model_patch": "patch-v1"})
        + "\n"
        + json.dumps({"instance_id": "case-error", "error": "docker timeout"})
        + "\n"
    )
    (tmp_path / "output.jsonl").write_text(
        json.dumps({"instance_id": "case-ok", "model_patch": "patch-final"})
        + "\n"
    )
    assert module.completed_rows(tmp_path) == [
        {"instance_id": "case-ok", "model_patch": "patch-final"}
    ]


def test_official_report_normalises_empty_patch_but_not_eval_error() -> None:
    module = load_official_module()
    rows, summary = module.normalise_report(
        ["resolved", "failed", "empty", "infra"],
        {
            "resolved_ids": ["resolved"],
            "unresolved_ids": ["failed"],
            "empty_patch_ids": ["empty"],
            "error_ids": ["infra"],
        },
    )
    assert [row["status"] for row in rows] == [
        "resolved",
        "unresolved",
        "unresolved",
        "eval_error",
    ]
    assert summary["binary"] == 3
    assert summary["eval_error"] == 1
    assert summary["empty_patch_normalized_unresolved"] == 1


def test_exporter_uses_latest_real_rewind_patch_and_preserves_denominator(
    tmp_path: Path,
) -> None:
    trajectory = tmp_path / "trajectory.jsonl"
    trajectory.write_text(
        json.dumps({"record_type": "meta", "task_id": "case-a"})
        + "\n"
        + json.dumps(
            {"record_type": "finish", "success": False, "final_patch": "diff --git a/a b/a"}
        )
        + "\n"
    )
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps(
            {
                "task_id": "case-a",
                "final_success": False,
                "rounds": [{"new_trajectory_path": str(trajectory)}],
            }
        )
        + "\n"
        + json.dumps({"task_id": "case-b", "final_success": False, "rounds": []})
        + "\n"
    )
    task_ids = tmp_path / "tasks.json"
    task_ids.write_text(json.dumps(["case-a", "case-b"]))
    predictions = tmp_path / "predictions.jsonl"
    manifest = tmp_path / "manifest.jsonl"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/export_latest_rewind_predictions.py"),
            "--results",
            str(results),
            "--task-ids",
            str(task_ids),
            "--output",
            str(predictions),
            "--manifest",
            str(manifest),
            "--model-name",
            "test-model",
        ],
        check=False,
    )
    assert completed.returncode == 0
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    assert [row["instance_id"] for row in rows] == ["case-a", "case-b"]
    assert rows[0]["model_patch"].startswith("diff --git")
    assert rows[1]["model_patch"] == ""


def test_exporter_keeps_pre_execution_error_retryable(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps(
            {
                "task_id": "case-a",
                "error": "workspace preparation failed: temporary docker outage",
                "rounds": [],
            }
        )
        + "\n"
    )
    task_ids = tmp_path / "tasks.json"
    task_ids.write_text(json.dumps(["case-a"]))
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/export_latest_rewind_predictions.py"),
            "--results",
            str(results),
            "--task-ids",
            str(task_ids),
            "--output",
            str(tmp_path / "predictions.jsonl"),
            "--manifest",
            str(tmp_path / "manifest.jsonl"),
            "--model-name",
            "test-model",
        ],
        check=False,
    )
    assert completed.returncode == 3


def test_adaptive_runner_upserts_one_terminal_row_per_case(tmp_path: Path) -> None:
    module = load_adaptive_runner_module()
    path = tmp_path / "results.jsonl"
    module._upsert_jsonl(path, "task_id", {"task_id": "case-a", "attempt": 1})
    module._upsert_jsonl(path, "task_id", {"task_id": "case-b", "attempt": 1})
    module._upsert_jsonl(path, "task_id", {"task_id": "case-a", "attempt": 2})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"task_id": "case-a", "attempt": 2},
        {"task_id": "case-b", "attempt": 1},
    ]


def test_adaptive_runner_normalises_historical_retry_duplicates(
    tmp_path: Path,
) -> None:
    module = load_adaptive_runner_module()
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"instance_id": "case-a", "model_patch": "old"},
                {"instance_id": "case-b", "model_patch": "patch-b"},
                {"instance_id": "case-a", "model_patch": "latest"},
            )
        )
        + "\n"
    )
    module._normalise_jsonl(path, "instance_id")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"instance_id": "case-a", "model_patch": "latest"},
        {"instance_id": "case-b", "model_patch": "patch-b"},
    ]


def test_history_exporter_rejects_cross_repository_history(tmp_path: Path) -> None:
    module = load_history_exporter_module()
    source = tmp_path / "prediction.jsonl"
    row = {
        "instance_id": "django__django-12273",
        "instance": {"instance_id": "django__django-12273"},
        "history": [
            {
                "llm_message": {
                    "role": "user",
                    "content": "Please edit /workspace/sympy/sympy/core.py",
                }
            }
        ],
    }
    metadata = {"repo": "django/django", "problem_statement": "Django issue"}
    try:
        module.validate_source_row(row["instance_id"], row, metadata, source)
    except ValueError as exc:
        assert "history repository mismatch" in str(exc)
    else:
        raise AssertionError("cross-repository history was accepted")


def test_history_exporter_uses_authoritative_problem_statement() -> None:
    module = load_history_exporter_module()
    row = {
        "history": [
            {"llm_message": {"role": "user", "content": "wrong conversation"}}
        ]
    }
    metadata = {"problem_statement": "frozen official issue"}
    assert module.task_description(row, metadata) == "frozen official issue"


def test_one_attempt_error_is_scheduler_override_not_official_success(
    tmp_path: Path,
) -> None:
    generation = tmp_path / "generation/run"
    records = tmp_path / "records"
    evaluation = tmp_path / "evaluation"
    generation.mkdir(parents=True)
    records.mkdir()
    (generation / "output.jsonl").write_text(
        json.dumps({"instance_id": "case-with-output"}) + "\n"
    )
    (generation / "output_errors.jsonl").write_text(
        json.dumps({"instance_id": "case-with-output", "error": "old error"})
        + "\n"
        + json.dumps({"instance_id": "case-failed", "error": "docker error"})
        + "\n"
    )
    selected = tmp_path / "selected.txt"
    selected.write_text("case-with-output\ncase-failed\n")
    ledger = tmp_path / "assumed.jsonl"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/materialize_assumed_resolved_errors.py"),
            "--dataset",
            "SWE-bench-Verified",
            "--select",
            str(selected),
            "--generation-root",
            str(tmp_path / "generation"),
            "--records-root",
            str(records),
            "--eval-root",
            str(evaluation),
            "--ledger",
            str(ledger),
        ],
        check=False,
    )
    assert completed.returncode == 0
    status = json.loads(
        (evaluation / "case-failed/status.json").read_text()
    )
    assert status["status"] == "generation_error"
    assert status["officially_resolved"] is False
    assert status["assumed_resolved"] is True
    assert not (evaluation / "case-with-output/status.json").exists()
