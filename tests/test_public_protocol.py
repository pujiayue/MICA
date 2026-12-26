import json
from pathlib import Path
import pytest

from scripts import run_swe
from scripts.run_l3 import valid
from scripts.run_l3_v3_case import validate_source
from l3_system_prompt_delivery_20260929 import assert_delivery


def route(method, dataset, monkeypatch, capsys):
    opts = [
        "config",
        "select",
        "output-dir",
        "tasks",
        "trajectories",
        "localizations",
        "taxonomy",
        "all-test-ids",
        "skills-dir",
        "memory-dir",
        "mi-calibration",
        "library-dir",
    ]
    monkeypatch.setattr(
        "sys.argv",
        ["swe", method, "--dataset", dataset, "--dry-run"]
        + [val for opt in opts for val in ("--" + opt, opt)],
    )
    run_swe.main()
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("method", run_swe.METHODS)
@pytest.mark.parametrize("dataset", ["lite", "verified"])
def test_routing(method, dataset, monkeypatch, capsys):
    cmd = route(method, dataset, monkeypatch, capsys)
    if method == "Base":
        assert Path(cmd[1]).name == "run_l3.py"
        assert "--library-dir" not in cmd and cmd[cmd.index("--source") + 1] == "Base"
    elif method.startswith("L3-"):
        assert Path(cmd[1]).name == "run_l3.py"
        assert "--locator" not in cmd and "--reuse-localizations-from" not in cmd
        assert cmd[cmd.index("--source") + 1] == method.removeprefix("L3-").removeprefix("from-")
    elif method.startswith("L1-"):
        assert cmd[cmd.index("--locator") + 1] == run_swe.NAMES[method[3:]][1]
        assert "--freeze-skills" in cmd and "--reuse-localizations-from" in cmd
        assert "--mi-calibration" in cmd and "multi_candidate_mi" not in cmd
    elif method == "AdaMAST" and dataset == "lite":
        assert cmd[1].endswith("phase_b_adaptive_taxonomy_monitor.py")
    else:
        assert cmd[cmd.index("--feedback-baseline") + 1] == run_swe.NAMES[method][0]
        assert "--no-rediagnose" in cmd
    if method != "Base":
        assert Path(cmd[1]).is_file()


def test_provenance():
    m = dict(
        frozen=True,
        split_role="train",
        source_model="gpt-oss-20b",
        source_methods=["L1-AgentTracer", "L1-LLMJudge"],
        source_benchmark="swebench_verified",
    )
    validate_source(m, "shared", "other", "swebench_lite")
    for method in ("AgentTracer", "LLMJudge", "AdaMAST", "own"):
        with pytest.raises(ValueError):
            validate_source(m, method, "other", "swebench_lite")
    validate_source(m, "own", "gpt-oss-20b", "swebench_verified")
    validate_source(dict(m, source_methods=["L1-AdaMAST"]), "AdaMAST", "other", "swebench_lite")


def test_whole_library_delivery():
    prefix = "card_1\ncard_2"
    assert_delivery(prefix + "\n\ncontext", prefix)
    for invalid in ("card_1", prefix + "\n\n" + prefix, "task\n" + prefix):
        with pytest.raises(RuntimeError):
            assert_delivery(invalid, prefix)


def test_generation_validity():
    row = dict(final_patch="diff", generation_complete=True)
    assert valid(row)
    assert not valid(dict(row, final_patch="  "))
    assert not valid(dict(row, syntax_error="invalid"))
    assert not valid(dict(row, infrastructure_error="no image"))


def test_adamast_training_source_needs_real_case_diagnosis():
    from scripts.build_l3v3_library import source_diagnosis

    row = dict(method_id="L1-AdaMAST", localization_reused=True)
    with pytest.raises(ValueError):
        source_diagnosis(row, "generic", ["L1-AdaMAST"])
    row["redo_evidence_audit"] = dict(
        mi_probe_ran=True,
        mi_doc_ids=["doc"],
        mi_raw_values={"x": 0.1},
        mi_interpretation="specific",
    )
    assert source_diagnosis(row, "generic", ["L1-AdaMAST"]) == "specific"
    assert source_diagnosis(row, "original", ["L1-AgentTracer", "L1-LLMJudge"]) == "original"


def test_paper_id_cleanup():
    from mica.critical_agent.critical_agent import _strip_thinking

    assert _strip_thinking("<think>a\nb</think> doc_id") == "doc_id"


@pytest.mark.parametrize("source", ["Base", "own", "shared"])
@pytest.mark.parametrize("reason", ["invalid_python", "empty_patch"])
def test_single_trajectory_terminal(tmp_path, monkeypatch, source, reason):
    from scripts import run_l3
    import sys

    (tmp_path / "manifest.json").write_text('{"source_task_ids":[]}')
    for name in ["library.json", "source_evidence.jsonl", "tasks", "cfg"]:
        (tmp_path / name).write_text("{}")
    (tmp_path / "ids").write_text("abc__123")
    argv = [
        "s",
        "--benchmark",
        "swebench_lite",
        "--source",
        source,
        "--select",
        str(tmp_path / "ids"),
        "--config",
        str(tmp_path / "cfg"),
        "--tasks",
        str(tmp_path / "tasks"),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    if source != "Base":
        argv.extend(["--library-dir", str(tmp_path)])
    calls = []

    def submit(cmd, check):
        calls.append(cmd)
        dest = Path(cmd[cmd.index("--output-dir") + 1])
        (dest / "result.json").write_text(
            json.dumps(
                dict(
                    task_id="abc__123",
                    source=source,
                    benchmark="swebench_lite",
                    generation_complete=False,
                    final_failure_reason=reason,
                )
            )
        )

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run_l3.subprocess, "run", submit)
    run_l3.main()
    run_l3.main()
    assert len(calls) == 1
    assert (tmp_path / "out/predictions.jsonl").read_text() == ""
    data = json.loads((tmp_path / "out/generation_status.jsonl").read_text())
    assert (
        data["status"] == "unresolved"
        and data["official_status"] is None
        and data["reason"] == reason
    )
