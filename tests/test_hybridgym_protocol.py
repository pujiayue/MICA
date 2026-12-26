"""Synthetic routing and integrity tests. No benchmark rows or model services required."""

import json
import pytest

import hybridgym_methods as methods
import hybridgym_protocol as protocol
import hybridgym_runtime as runtime
import run_hybridgym as runner
import run_swe
from vep_injector import EXPECTED_ALGORITHM, EXPECTED_STAGES
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mirca.critical_agent.critical_agent import AnalysisResult
from mirca.evaluation import feedback_baselines as monitors


@pytest.fixture
def work(tmp_path, monkeypatch):
    for mod in (methods, protocol, runtime, runner):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        if hasattr(mod, "DATA"):
            monkeypatch.setattr(mod, "DATA", tmp_path)
    return tmp_path


@pytest.mark.parametrize("model", runtime.MODELS)
def test_complete_table(work, model):
    plan = runner.plan(model, protocol.ARMS)
    assert len(plan["methods"]) == len(set(plan["methods"])) == 9
    assert set(plan["methods"]) <= set(run_swe.PAPER_METHODS)
    assert plan["profile"]["max_iterations"] == 30
    assert plan["profile"]["per_request_seed"] is None
    order = plan["stages"]
    assert len(order) == len(set(order))
    for arm in protocol.L1:
        assert order.index(arm[3:]) < order.index(arm)
        assert order.index("skills_training") < order.index(arm)
    assert ("train_baseline_repair" in order) == (model in protocol.CRITIC_MODELS)
    assert protocol.stages(model, ["l3_shared"]) == ["l3_shared"]
    assert protocol.stages(model, ["adamast"]) == ["train_initial", "adamast"]
    assert plan["cutoff"] == 0.28
    assert run_swe.MAIN_CUTOFF == 0.30


def test_balanced_split_no_input_order_dependency():
    rows = [
        dict(repo=r, instance_id=r + str(i))
        for r, size in zip("abc", [3, 5, 4])
        for i in range(size)
    ]
    train, test = protocol.split_cases(rows)
    assert len(train) == len(test) == 6
    assert not set(train) & set(test)
    assert (train, test) == protocol.split_cases(reversed(rows))
    for repo in "abc":
        assert (
            abs(sum(x.startswith(repo) for x in train) - sum(x.startswith(repo) for x in test)) <= 1
        )


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"metric": {}},
        {"metric": True},
        {"entropy": float("nan")},
        {"attention": {"_approx": True, "value": 1}},
        {"error": "unavailable"},
    ],
)
def test_missing_probe_measurement(raw):
    assert not methods.real_probes(raw)


def test_self_bank_rejects_test_sources_and_edits(work):
    model = "qwen35_4b"
    path = protocol.prefix_path(model, "l3_self")
    path.mkdir(parents=True)
    prefix = path / "prefix.txt"
    prefix.write_text(
        "## Training-derived conditional repair gates\nInstruction\n"
        + next(iter(EXPECTED_STAGES.values()))
        + " — example\nSTOP — done"
    )
    (work / "train.txt").write_text("training\n")
    manifest = dict(
        model=runtime.MODELS[model],
        arm="l3_self",
        source="hybridgym_train_recovered",
        train_sha256=runtime.sha(work / "train.txt"),
        algorithm=EXPECTED_ALGORITHM,
        frozen=True,
        source_task_ids=["heldout"],
        prefix_sha256=runtime.sha(prefix),
    )

    def read():
        runtime.save(path / "manifest.json", manifest)
        return protocol.read_prefix(model, "l3_self", ["training"], ["heldout"])

    with pytest.raises(ValueError, match="overlapping"):
        read()
    manifest.update(source_task_ids=["training"])
    assert read()[0] == prefix.read_text()
    prefix.write_text("modified")
    with pytest.raises(ValueError, match="unverified"):
        read()


@pytest.mark.parametrize(
    "backend,provider",
    [
        ("agenttracer", monitors.HistoricalDirectProvider),
        ("llm_judge", monitors.LLMJudgeFeedbackProvider),
        ("adamast", monitors.AdaMASTFeedbackProvider),
    ],
)
def test_mrr_reuses_original_diagnosis(work, monkeypatch, backend, provider):
    key = "qwen35_4b"
    model = runtime.MODELS[key]
    case = "fixture"
    task = {"instance_id": case}
    path = work / "trace"
    trace = TrajectoryRecorder(path)
    trace.start("unit", case, "synthetic task", "fixture", model)
    step = TrajectoryStep.create(1, "terminal", "pwd", "directory")
    trace.record_step(step)
    trace.finish(False)
    baseline = dict(
        instance_id=case, metadata={"model": model}, trajectory=str(path), verdict="empty"
    )
    calls = []

    def locate(self, meta, steps):
        calls.append("monitor")
        return monitors.FeedbackAttribution(
            backend, model, step.step_id, 1, "reason", "suggestion", "monitor feedback", 0.8, "raw"
        )

    class FakeAnalysis:
        def analyze_frozen_location(self, trace_path, **kwargs):
            calls.append("analysis")
            assert kwargs["error_step_index"] == 1
            assert kwargs["error_step_id"] == step.step_id
            assert kwargs["locator_reason"] == "reason"
            assert kwargs["skill_min_similarity"] == protocol.HYBRID_CUTOFF
            return AnalysisResult(
                "unit",
                step.step_id,
                None,
                None,
                "fixture analysis",
                [],
                0.7,
                None,
                None,
                probe_results={"entropy": 0.2},
                mi_doc_ids=["fixture"],
                skill_retrieval_ran=True,
                skill_query="fixture",
                locator_step_frozen=True,
            )

        def generate_act_feedback(self, *args, **kwargs):
            return "check the fixture"

    def redo(task, key, url, job, feedback, baseline):
        return {"message": feedback(1, [])}

    monkeypatch.setattr(provider, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(provider, "analyze", locate)
    monkeypatch.setattr(methods, "verify_frozen", lambda *args: None)
    monkeypatch.setattr(methods, "critical", lambda *a, **kw: FakeAnalysis())
    monkeypatch.setattr(methods, "bounded_redo", redo)

    def run(arm, src=baseline):
        return methods.recover(task, key, arm, "http://localhost", work / arm, src, [], [case])

    paired = "l1_" + backend
    assert run(paired, {**baseline, "verdict": "correct"})["source"] == "CARRY_BASELINE_CORRECT"
    with pytest.raises(FileNotFoundError, match="missing paired"):
        run(paired)
    pure = run(backend)
    assert pure["message"] == "monitor feedback"
    ledger = work / "runs" / key / backend / "completed" / "fixture.json"
    runtime.save(ledger, pure)
    row = run(paired)
    assert row["localization_result"] == pure["localization_result"]
    assert row["localization_reused"] and row["probe_ran"]
    assert "monitor feedback" in row["message"] and "check the fixture" in row["message"]
    assert run(paired)["message"] == row["message"]
    assert calls == ["monitor", "analysis"]
    audit = json.loads((work / paired / "mi_skills_round1.json").read_text())
    assert audit["evidence"]["no_skill_match"]
    runtime.save(ledger, {**pure, "localization_immutable_digest": "changed"})
    with pytest.raises(ValueError, match="changed frozen"):
        run(paired)
    path.write_text(path.read_text().replace("synthetic task", "changed task"))
    with pytest.raises(ValueError, match="changed source"):
        run(paired)


def test_single_case_schedule_preserves_pairing():
    import check_hybridgym_case as single

    arms = [arm for wave in single.WAVES for arm in wave]
    assert len(arms) == len(set(arms)) == 9
    assert set(arms) == set(protocol.ARMS)
    wave_of = {arm: i for i, layer in enumerate(single.WAVES) for arm in layer}
    for arm in protocol.L1:
        assert wave_of[arm[3:]] < wave_of[arm]
    assert wave_of["baseline"] < min(wave_of[b] for b in ("agenttracer", "llm_judge"))


def test_separate_single_case_root(work):
    import check_hybridgym_case as single

    root = work / "runs" / "gptoss20b"
    root.mkdir(parents=True)
    with pytest.raises(ValueError, match="held-out"):
        single.bind_inputs("gptoss20b", "train", ["train"], ["test"], root)
    runtime.save(root / "protocol.json", {})
    with pytest.raises(ValueError, match="separate"):
        single.bind_inputs("gptoss20b", "test", ["train"], ["test"], root)
    runtime.save(root / "single_case.json", {})
    with pytest.raises(ValueError, match="separate"):
        protocol.bind_run("gptoss20b")


def test_single_case_redo_audit(work):
    from check_hybridgym_case import verify_redo
    from hashlib import sha256

    case = "demo"
    job = work / "jobs" / case
    trace = job / "round1" / "technical-1" / "trajectory.jsonl"
    trace.parent.mkdir(parents=True)
    feedback = "Review the fixture."
    prompt = feedback + "\nPlease redo the localization task and leave your comments."
    recorder = TrajectoryRecorder(trace)
    recorder.start("unit", case, prompt, "fixture", "model")
    recorder.record_step(TrajectoryStep.create(1, "terminal", "pwd", "directory"))
    recorder.finish(False)
    runtime.save(
        trace.parent / "act_input_audit.json",
        dict(
            prompt_sha256=sha256(prompt.encode()).hexdigest(),
            redo_feedback_sha256=sha256(feedback.encode()).hexdigest(),
        ),
    )
    runtime.save(
        job / "round1" / "completed.json",
        dict(trajectory=str(trace), metadata=dict(actual_response_events=1)),
    )
    record = dict(
        localization_digest="bound",
        probe_ran=True,
        redo_feedback=feedback,
        evidence=dict(
            mi_probe_ran=True,
            mi_doc_ids=["card"],
            mi_raw_values={"test_probe": {"value": 1}},
            skill_retrieval_ran=True,
            skill_min_similarity=protocol.HYBRID_CUTOFF,
            no_skill_match=True,
            skill_ids=[],
        ),
    )
    row = dict(
        localization_immutable_digest="bound", bounded_rounds=[dict(round=1, trajectory=str(trace))]
    )
    runtime.save(job / "mi_skills_round1.json", record)
    assert verify_redo(work, case, row) == ["test_probe"]
    runtime.save(job / "mi_skills_round1.json", {**record, "redo_feedback": "substituted"})
    with pytest.raises(ValueError, match="differs"):
        verify_redo(work, case, row)
    audit = trace.parent / "act_input_audit.json"
    runtime.save(
        audit,
        {
            **json.loads(audit.read_text()),
            "redo_feedback_sha256": sha256(b"substituted").hexdigest(),
        },
    )
    with pytest.raises(ValueError, match="delivered prompt"):
        verify_redo(work, case, row)
    record["evidence"]["mi_raw_values"] = {}
    runtime.save(job / "mi_skills_round1.json", record)
    with pytest.raises(ValueError, match="incomplete"):
        verify_redo(work, case, row)


def test_single_case_dispatch_checks_real_events(work):
    import check_hybridgym_case as single
    from hashlib import sha256

    path = work / "jobs" / "demo" / "run"
    path.mkdir(parents=True)
    row = dict(
        trajectory=str(path / "trajectory.jsonl"),
        metadata=dict(iterations=1, actual_response_events=1, model="fixture"),
    )
    runtime.save(
        path / "act_input_audit.json",
        dict(model="fixture", profile=runtime.PROFILE, prompt_sha256=sha256(b"task").hexdigest()),
    )
    events = [
        dict(kind="SystemPromptEvent", system_prompt={"text": "guide\n\nsystem"}),
        dict(kind="MessageEvent", source="user", llm_message={"content": [{"text": "task"}]}),
        dict(kind="ActionEvent", source="agent", llm_response_id="response"),
    ]

    def write():
        (path / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events))

    write()
    assert single.verify_dispatch(work, "demo", row, "guide") == 1
    with pytest.raises(ValueError, match="VEP prefix"):
        single.verify_dispatch(work, "demo", row, "unrelated")
    events.pop()
    write()
    with pytest.raises(ValueError, match="Act responses"):
        single.verify_dispatch(work, "demo", row)
    events[1]["llm_message"]["content"][0]["text"] = "modified"
    write()
    with pytest.raises(ValueError, match="prompt mismatch"):
        single.verify_dispatch(work, "demo", row)
