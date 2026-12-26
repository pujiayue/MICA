"""Offline protocol checks. Fixtures never stand in for benchmark outcomes."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

from test_localized_redo import evidence, localization
from test_frozen_skill_retriever import _skill
from test_public_protocol import route
from mirca.act_agent.instance_tools import EDITOR, decode
from mirca.critical_agent.frozen_skill_retriever import FrozenDiagnosticSkillRetriever as Retriever
from mirca.critical_agent.skill_policy import MAIN_CUTOFF, CASE_CUTOFF, SENSITIVITY_CUTOFFS
from mirca.evaluation.localized_redo import compose_redo_feedback
from mirca.evaluation.source_ablation import case_feedback, readings, validate_readings
from mirca.evaluation.training_retry_policy import should_retry_locator_with_ground_truth
from mirca.probes.validate import measure
from scripts.run_study import matrix, category, category_delta, paired, report
from scripts.study_protocol import bind, sources, sha, check_reference, validate_inputs
from scripts.build_vep_library import exclusion_reason, recovery_fields


@pytest.mark.parametrize("method", ["L1-AgentTracer", "L1-LLMJudge", "L1-AdaMAST"])
@pytest.mark.parametrize("dataset", ["lite", "verified"])
def test_published_defaults(method, dataset, monkeypatch, capsys):
    argv = route(method, dataset, monkeypatch, capsys)
    for option, expected in [
        ("--skill-min-similarity", "0.30"),
        ("--skill-retrieval-top-k", "3"),
        ("--act-max-iterations", "500"),
        ("--max-rounds", "3"),
    ]:
        assert argv[argv.index(option) + 1] == expected


def test_study_matrix():
    assert MAIN_CUTOFF == CASE_CUTOFF == 0.30
    assert SENSITIVITY_CUTOFFS == (0.2, 0.4)
    all_arms = matrix("all")
    assert len(all_arms) == len(set(a.name for a in all_arms)) == 23
    for a in all_arms:
        if "cutoff-" in a.name:
            assert a.cutoff in (0.2, 0.4)
            assert a.skill_k == 3 and a.steps == 500
        else:
            assert a.cutoff == 0.3
    for x, y in zip(matrix("timing")[::2], matrix("timing")[1::2]):
        assert x.pair == y.pair and x.evidence == "monitor" and y.evidence != "monitor"
        assert (x.cutoff, x.steps, x.skill_k) == (y.cutoff, y.steps, y.skill_k)


def test_threshold_before_limit_and_entity_filter():
    obj = object.__new__(Retriever)
    scores = [0.97, 0.42, 0.35, 0.30, 0.299999, 0.23, 0.199999]
    obj._skills = [_skill(str(i)) for i in range(len(scores))]
    obj._skills[0].analysis_procedure = "Transformer attention mask"
    obj._index = NS(search=lambda q, top_k: list(enumerate(scores))[:top_k])
    q = "NDData.mask astropy.nddata"

    def hits(**kw):
        return [x.cosine_similarity for x in obj.retrieve(q, enforce_entity_types=True, **kw)]

    assert hits() == [0.42, 0.35, 0.3]
    assert hits(top_k=7) == [0.42, 0.35, 0.3]
    assert hits(top_k=7, min_similarity=0.2) == [0.42, 0.35, 0.30, 0.299999, 0.23]
    assert hits(min_similarity=0.4) == [0.42]
    assert hits(top_k=1) == [0.42]
    scores[:] = [0.29999]
    assert obj.retrieve("query") == []


@pytest.mark.parametrize("mode", ["monitor", "llm-only", "mi-only", "skills-only", "full"])
def test_visible_information(mode):
    loc = localization()
    text = compose_redo_feedback(loc, evidence(), next_actions="verify", mode=mode)
    assert text.startswith(loc.locator_feedback)
    assert (text == loc.locator_feedback) == (mode == "monitor")
    assert ("MI-1" in text) == (mode in {"mi-only", "full"})
    assert ("skill-1" in text) == (mode in {"skills-only", "full"})


def test_no_skill_has_no_padding():
    text = compose_redo_feedback(
        localization(),
        evidence(skills=(), no_skill_match=True, skill_min_similarity=0.3),
        next_actions="check",
    )
    assert "no_skill_match" in text and "0.30" in text and "skill-1" not in text


def toy_spec():
    return dict(
        task_id="synthetic",
        source_index=1,
        step=2,
        hypotheses=["alpha", "beta"],
        checks=["Check alpha", "Check beta"],
        applicable_skill_ids=["skill-1"],
    )


def case_scores():
    def score(prefix, claim):
        value = -0.25 if "MASKED" not in prefix and "alpha" in claim else -1
        return {"tokens": 1, "mean": value, "logprobs": [value]}

    return readings(
        "sample", "example", "quote", score, hypotheses=toy_spec()["hypotheses"], source_index=1
    )


def test_two_orders():
    data = case_scores()
    validate_readings(data)
    assert [r["shift"] for r in data] == [0.75, 0.75]
    data[1]["masked"]["alternatives"][1]["logprobs"][0] = -0.12
    with pytest.raises(ValueError):
        validate_readings(data)


def test_case_pair():
    loc = localization(error_step=toy_spec()["step"])
    ev = evidence(skill_min_similarity=0.3)
    packet = dict(
        **toy_spec(),
        quote="example",
        cutoff=0.3,
        matched_skills=[dict(id="skill-1", similarity=0.71)],
        readings=case_scores(),
    )

    def render(arm="full", **kw):
        return case_feedback(loc, ev, dict(packet, arm=arm, **kw))

    assert "nats per token" not in render("no-mi")
    assert "nats per token" in render("scores-only") and "Check alpha" not in render("scores-only")
    assert "Check alpha" in render()
    packet["readings"][0]["shift"] = -1
    with pytest.raises(ValueError, match="direction"):
        render()
    packet["readings"][1]["shift"] = -1
    assert "Check beta" in render()
    for c in (0.2, 0.29, 0.4):
        with pytest.raises(ValueError):
            render("no-mi", cutoff=c)
    with pytest.raises(ValueError):
        render("no-mi", matched_skills=[])


def test_case_without_matches():
    loc = localization(error_step=toy_spec()["step"])
    ev = evidence(skills=(), no_skill_match=True, skill_min_similarity=0.3)
    packet = dict(
        **toy_spec(), arm="no-mi", quote="q", cutoff=0.30, matched_skills=[], readings=case_scores()
    )
    assert "no_skill_match" in case_feedback(loc, ev, packet)


def test_split_and_new_directory(tmp_path):
    d = tmp_path
    for f, content in {
        "train": ["a", "b"],
        "test": ["c"],
        "config": {"llm": {}},
        "memory/1.json": {"task_id": "a", "provenance": {"split_role": "train"}, "success": True},
        "skills/one/skill.json": {
            "skill_id": "d",
            "source_cases": [{"task_id": "a"}, {"task_id": "b"}],
        },
        "trajectories/one.jsonl": {},
    }.items():
        p = d / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(content))
    a = NS(
        train_ids=d / "train",
        all_test_ids=d / "test",
        select=d / "test",
        config=d / "config",
        skills_dir=d / "skills",
        memory_dir=d / "memory",
        trajectories=d / "trajectories",
        method="L1-AgentTracer",
        cutoff=0.3,
        steps=500,
        skill_k=3,
        evidence="full",
        dataset="lite",
        output_dir=d / "out",
        source_ablation=d / "test",
    )
    validate_inputs(a)
    validate_inputs(a)
    a.cutoff = 0.2
    with pytest.raises(ValueError, match="Appendix D"):
        validate_inputs(a)
    a.cutoff = 0.3
    (d / "trajectories/one.jsonl").write_text('{"different":true}')
    with pytest.raises(ValueError, match="inputs changed"):
        validate_inputs(a)
    (d / "train").write_text("a\nb\nc")
    with pytest.raises(ValueError, match="overlapping"):
        sources(a)
    (d / "config").write_text(
        '{"llm":{},"probes":{"train_layer_norms":{"1":{}},"train_reference_ids":["c"]}}'
    )
    with pytest.raises(ValueError):
        check_reference(d / "config", {"a", "b"})


def test_two_reads_max():
    seq = [{"layer_norms": {"0": float("nan")}}, {"layer_norms": {"0": 2}}]

    def read(*args):
        return NS(success=True, metrics=seq.pop(0))

    assert measure(read, "get_hidden_state_norm", "id", "path").metrics["layer_norms"] == {"0": 2}
    seq.extend([{"_mock": True}, {"layer_norms": {"x": -1}}, {"layer_norms": {"x": 3}}])
    with pytest.raises(RuntimeError, match="failed twice"):
        measure(read, "get_hidden_state_norm", "id", "path")
    assert len(seq) == 1


def test_assistance_only_after_ordinary():
    eligible = dict(
        attempted_redo=True,
        final_success=False,
        ground_truth_assisted=False,
        ca_analysis_failed=False,
        infrastructure_failure=False,
        stale_validation_protocol=False,
    )
    assert should_retry_locator_with_ground_truth(**eligible)
    for key in eligible:
        assert not should_retry_locator_with_ground_truth(
            **dict(eligible, **{key: not eligible[key]})
        )


def test_two_sources_then_update(tmp_path):
    from mirca.critical_agent.critical_agent import CriticalAgent
    from mirca.critical_agent.skill_manager import SkillManager

    ca = CriticalAgent.__new__(CriticalAgent)
    ca.skills = SkillManager(str(tmp_path))
    ca.config = {"model": "fixture"}
    a = NS(
        skill_decision="ADD",
        skill_used=None,
        mechanism_explanation="examine state",
        predicted_error_type="logic",
        skill_reasoning="cause",
    )
    ca._summarize_new_skill = lambda details, body: dict(
        skill_name="goal", analysis_procedure="trace values", success_criteria="validated"
    )

    def commit(t):
        return ca.commit_training_outcome(
            a,
            recovered=True,
            observation="passed",
            source_case={
                "task_id": t,
                "training_event": "official_ca_recovery",
                "source_trajectory_sha256": "a" * 64,
                "validation_protocol": "external",
                "split_role": "train",
            },
        )

    assert commit("alpha") == commit("alpha") == "PENDING"
    assert commit("beta") == "ADD"
    (skill,) = ca.skills.list_skills()
    assert {s["task_id"] for s in skill.source_cases} == {"alpha", "beta"}
    a.skill_used = skill.skill_id
    a.skill_decision = "UPDATE"
    called = []

    def create(**kwargs):
        called.append(kwargs["messages"])
        reply = dict(
            update_type="UPDATE",
            updated_description="new procedure",
            updated_success_criteria="checked twice",
            change_summary="improved",
        )
        return NS(choices=[NS(message=NS(content=json.dumps(reply)))])

    ca._client = NS(chat=NS(completions=NS(create=create)))
    assert commit("gamma") == "UPDATE"
    assert called and "trace values" in str(called[0])
    assert (tmp_path / skill.skill_id / "versions" / "1.0.json").exists()


def test_l3_delivered_advice():
    msg = "original\n4. Redo and verification [PRESERVE]\ncheck the path"
    row = {"localization_result": {"error_reason": "wrong path"}}
    assert recovery_fields(row, {"ca_feedback": msg}) == ("wrong path", "check the path")
    assert exclusion_reason("repair first, then pip install x", "")
    assert not exclusion_reason("do not pip install x", "")
    assert exclusion_reason("", "diff\n+sys.path.insert(0, lib)")


def test_editor_and_prefix(tmp_path):
    text = EDITOR.replace("/tmp/.mirca-edit", str(tmp_path / "state"))
    path = tmp_path / "a.txt"

    def call(cmd, **data):
        payload = json.dumps(dict(path=str(path), command=cmd, **data))
        assert (
            decode(NS(action_type="file_editor", action_content=payload), "id")[1]["command"] == cmd
        )
        subprocess.run([sys.executable, "-c", text], input=payload, text=True, check=True)

    call("create", file_text="first")
    call("str_replace", old_str="first", new_str="second")
    call("undo_edit")
    assert path.read_text() == "first"
    call("undo_edit")
    assert not path.exists()
    with pytest.raises(ValueError):
        decode(NS(action_type="terminal", action_content='{"command":"x","is_input":true}'), "id")


def test_pairs():
    assert category("Incorrect behavior") == "logic"
    assert category("logic and syntax") == "compound_verification"
    assert category("tool use") == "tool_edit"
    assert category("ambiguous syntax") == "compound_verification"
    assert (
        category_delta({"a": "logic", "b": "tool_edit"}, {"b"}, {"a"}, 10)["logic"]["net_pp"] == -10
    )
    assert paired({"a": 4, "b": 5}, {"a": 2, "b": 8})["mean_delta_s"] == -0.5


def test_case_report_does_not_credit_the_other_149_tasks(tmp_path):
    from scripts.run_study import Arm

    d = tmp_path / "AgentTracer" / "full"
    d.mkdir(parents=True)
    (tmp_path / "test").write_text("selected other")
    (tmp_path / "selected").write_text('["selected"]')
    evidence_log = evidence(skill_min_similarity=0.30).to_audit_dict()
    evidence_log.update(
        arm="full",
        source_ablation={
            "arm": "full",
            "cutoff": 0.3,
            "matched_skills": [{"id": "skill-1", "similarity": 0.71}],
        },
    )
    bind(d / "frozen_input.json", {"key": "value"})
    result = {
        "task_id": "selected",
        "trajectory_id": "frozen",
        "rounds": [{"round_num": 1}],
        "localization_immutable_digest": "example",
        "redo_evidence_audit": evidence_log,
    }
    results = d / "results.jsonl"
    results.write_text(json.dumps(result))
    pred = d / "predictions.jsonl"
    pred.write_text(json.dumps({"instance_id": "selected", "model_patch": "fixture"}))
    bind(d / "evaluation.json", dict(run_id="fixture", results=sha(results), sha256=sha(pred)))
    p = d / "logs/run_evaluation/fixture/mirca/selected/report.json"
    a = NS(select=tmp_path / "selected", all_test_ids=tmp_path / "test", output_dir=tmp_path)

    def info():
        return report(a, ["AgentTracer"], [Arm("full")], single_case=True)["AgentTracer"]["full"]

    assert info()["resolved"] is None
    bind(
        p,
        {
            "selected": {
                "resolved": False,
                "tests_status": {
                    "FAIL_TO_PASS": {"success": [], "failure": ["x"]},
                    "PASS_TO_PASS": {"success": ["a", "b"], "failure": []},
                },
            }
        },
    )
    r = info()
    assert r["resolved"] == 0 and r["test_n"] == 1 and r["official_resolved"] is False
    assert r["tests"]["FAIL_TO_PASS"]["rate"] == 0 and r["tests"]["PASS_TO_PASS"]["passed"] == 2
    pred.write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        info()


def test_guard_wrong_delivery():
    from scripts.run_study import Arm, validate_delivery

    audit = evidence(skill_min_similarity=0.3).to_audit_dict()
    audit["arm"] = "full"
    assert validate_delivery(dict(redo_evidence_audit=audit), Arm("full")) == [("skill-1", 0.71)]
    for field, value in [
        ("skill_similarity", [0.2999]),
        ("skill_min_similarity", 0.2),
        ("skill_retrieval_ran", False),
        ("no_skill_match", True),
    ]:
        with pytest.raises(ValueError):
            validate_delivery(dict(redo_evidence_audit=dict(audit, **{field: value})), Arm("full"))


def test_low_level_case_rejects_sensitivity_override(monkeypatch):
    from scripts import run_swe

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_swe.py",
            "L1-AgentTracer",
            "--dataset",
            "lite",
            "--dry-run",
            "--config",
            "config",
            "--select",
            "select",
            "--output-dir",
            "out",
            "--tasks",
            "tasks",
            "--trajectories",
            "traces",
            "--skills-dir",
            "frozen",
            "--memory-dir",
            "good",
            "--localizations",
            "at",
            "--mi-calibration",
            "cal",
            "--source-ablation",
            "packet",
            "--cutoff",
            "0.2",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_swe.main()
    assert exc.value.code == 2


def test_unobserved_git_patch_must_not_refire_the_agent():
    source = (Path(__file__).parents[1] / "mirca" / "act_agent" / "replay_engine.py").read_text()
    assert "EmptyPatchCritic" not in source and "empty_patch_refinement_max" not in source


def test_appendix_plan_shares_one_frozen_input_and_main_cutoff(tmp_path, monkeypatch, capsys):
    from scripts import run_case_study as cli
    from mirca.error_locator import agentracer
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
    from mirca.evaluation.source_ablation import ACTOR

    TASK, SOURCE, STEP = (toy_spec()[key] for key in ("task_id", "source_index", "step"))

    def write(name, data):
        target = tmp_path / name
        target.write_text(data if isinstance(data, str) else json.dumps(data))
        return target

    loc = dict(mode="proxy", model="test-locator", base_url="http://localhost/v1")
    act = dict(model="openai/" + ACTOR, temperature=1, top_p=0.95, max_tokens=8192)
    config = write("cfg.yaml", dict(llm=dict(agentracer=loc, act_agent=act)))
    traces = tmp_path / "traces"
    traces.mkdir()
    sample = [
        dict(
            record_type="meta",
            task_id=TASK,
            trajectory_id="fixture",
            task_description="unit test only",
            benchmark="swebench_lite",
            started_at="",
            model=act["model"],
        )
    ]
    for index in range(1, STEP + 1):
        sample.append(
            dict(
                record_type="step",
                step_id=f"s{index}",
                step_index=index,
                timestamp="",
                action_type="terminal",
                action_content="pwd",
                observation="test contract" if index == SOURCE else "example",
            )
        )
    sample.append(dict(record_type="finish", success=False))
    trace = write("traces/test.jsonl", "\n".join(map(json.dumps, sample)))
    meta, steps = TrajectoryRecorder.load(trace)
    record = dict(
        task_id=TASK,
        trajectory_id="fixture",
        feedback_method=agentracer.METHOD,
        feedback_model=loc["model"],
        agentracer_identity=agentracer.identity(loc),
        attribution_input_sha256=agentracer.digest(meta, steps),
        ground_truth_assisted=False,
        error_step_index=STEP,
        error_step_id=f"s{STEP}",
        locate_reason="fixture",
        locator_raw_output=f"<think>fixture</think><answer>act_agent|{STEP}</answer>",
        rounds=[dict(round_num=1, error_step_id=f"s{STEP}", ca_feedback="fixture")],
    )
    args = dict(
        config=config,
        case_spec=write("input.json", toy_spec()),
        tasks=write("tasks.json", []),
        trajectories=traces,
        select=write("selected.json", [TASK]),
        train_ids=write("train", ["train"]),
        all_test_ids=write("test", [TASK]),
        at=write("at.jsonl", record),
        skills_dir=tmp_path / "skills",
        memory_dir=tmp_path / "memory",
        mi_calibration=write("cal.json", {}),
        output_dir=tmp_path / "out",
    )
    argv = ["case", "--stage", "plan"]
    for key, val in args.items():
        argv.extend(["--" + key.replace("_", "-"), str(val)])
    monkeypatch.setattr(sys, "argv", argv)
    from types import SimpleNamespace
    assert cli.prepare(SimpleNamespace(**args, excerpt=None))[0]["skill_excerpt_chars"] == 50
    write("input.json", dict(toy_spec(), skill_excerpt_chars=51))
    with pytest.raises(ValueError, match="50 characters"):
        cli.prepare(SimpleNamespace(**args, excerpt=None))
    write("input.json", toy_spec())
    cli.main()
    commands = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert len(commands) == 3
    assert {cmd[cmd.index("--cutoff") + 1] for cmd in commands} == {"0.30"}
    assert {Path(cmd[cmd.index("--source-ablation") + 1]).stem for cmd in commands} == {
        "no-mi",
        "scores-only",
        "full",
    }
    assert not (tmp_path / "out").exists()


def test_instance_diff_compared_to_restored_state(tmp_path):
    from mirca.act_agent.instance_tools import Instance
    from hashlib import sha256

    box = Instance("task", "a" * 40, tmp_path, tmp_path / "audit.jsonl")
    box.prefix_sha256 = sha256(b"prefix").hexdigest()
    assert box.record_final_diff("prefix") is False
    assert box.record_final_diff("new edit") is True
    assert json.loads(box.audit.read_text().splitlines()[0])["nonempty"] is True


def test_case_multiview_is_scoped_and_filters_before_application(monkeypatch):
    from mirca.evaluation.source_ablation import query_views, eligible_skills
    from mirca.skills.embedding_service import MockEmbeddingService

    bank = [_skill(key) for key in ("a", "b", "c", "d", "e")]
    r = Retriever(bank, MockEmbeddingService(dim=16))
    query = "Task description: sample\nLocator-selected step: 2\nAction: look\nObservation: fixture\nLocator reason: example"
    views = query_views(query)
    assert "fixture" in views[0] and "fixture" not in views[1] and "example" in views[1]
    assert "example" not in views[2]

    def search(text, top_k):
        assert top_k == 5
        return list(
            enumerate(
                [
                    [0.10, 0.50, 0.10, 0.10, 0.10],
                    [0.20, 0.15, 0.60, 0.10, 0.10],
                    [0.30, 0.25, 0.05, 0.29, 0.30],
                ][views.index(text)]
            )
        )

    monkeypatch.setattr(r._index, "search", search)
    ranked, scores = r.retrieve_case(query, top_k=3, min_similarity=CASE_CUTOFF)
    assert scores["a"] == [0.10, 0.20, 0.30]
    assert [s.skill.skill_id for s in ranked] == ["c", "b", "a"]
    assert [s.skill.skill_id for s in eligible_skills(ranked, ["a", "c", "d", "e"])] == ["a", "c"]
    assert eligible_skills(ranked, ["d"]) == []
    assert [s.skill.skill_id for s in r.retrieve(query)] == ["b"]


@pytest.mark.parametrize(
    "change",
    [
        {"source_index": 2},
        {"step": True},
        {"hypotheses": ["same", "same"]},
        {"checks": ["only"]},
        {"applicable_skill_ids": ["a", "a"]},
        {"gold_patch": "forbidden"},
    ],
)
def test_reject_invalid_case_manifest(change):
    from mirca.evaluation.source_ablation import validate_spec

    with pytest.raises(ValueError):
        validate_spec({**toy_spec(), **change})


def test_external_card_registry_is_pinned(tmp_path, monkeypatch):
    from scripts.vep_card_instructions import read_cards

    monkeypatch.delenv("MIRCA_VEP_CARD_INSTRUCTIONS", raising=False)
    with pytest.raises(ValueError):
        read_cards(["a"])
    registry = tmp_path / "private.json"
    monkeypatch.setenv("MIRCA_VEP_CARD_INSTRUCTIONS", str(registry))
    registry.write_text(json.dumps({"a": "WHEN input; DO operation; CHECK invariant"}))
    values, expected = read_cards(["a"])
    assert values == json.loads(registry.read_text())
    registry.write_text(json.dumps({"a": "WHEN input; DO another; CHECK invariant"}))
    with pytest.raises(ValueError, match="changed"):
        read_cards(["a"], expected)
    with pytest.raises(ValueError, match="instruction"):
        read_cards(["a", "b"])


def test_code_only_export_rejects_embedded_data(tmp_path):
    from scripts.check_public_tree import audit

    (tmp_path / "README.md").write_text("unit test")
    assert not list(audit(tmp_path))
    (tmp_path / "example.py").write_text("org__" + "demo-" + "100")
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "data").mkdir()
    assert {str(item) for item, _ in audit(tmp_path)} == {"example.py", "report.json", "data"}


def test_case_private_excerpt_limit():
    from mirca.evaluation.source_ablation import skill_excerpts, validate_spec

    with pytest.raises(ValueError):
        validate_spec(dict(toy_spec(), skill_excerpt_chars=0))
    skill = NS(skill=NS(skill_id="skill-1", analysis_procedure=["abc", "def"]))
    snippets = skill_excerpts([skill], 5)
    assert snippets == [dict(id="skill-1", text="abc d")]
    packet = dict(
        **toy_spec(),
        arm="no-mi",
        quote="q",
        cutoff=0.3,
        skill_excerpt_chars=5,
        skill_excerpts=snippets,
        readings=case_scores(),
        matched_skills=[dict(id="skill-1", similarity=0.71)],
    )
    text = case_feedback(
        localization(error_step=packet["step"]), evidence(skill_min_similarity=0.3), packet
    )
    assert "- skill:skill-1: abc d" in text and "abc def" not in text
