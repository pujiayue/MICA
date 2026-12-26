import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.error_locator import agentracer as locator
from scripts import run_agenttracer as at
from scripts.run_ca_rewind_loop import load_reusable_diagnoses, validate_reusable_diagnosis


@pytest.fixture
def sample(tmp_path):
    records = [
        dict(
            record_type="meta",
            task_id="proj-1",
            trajectory_id="t",
            task_description="Fix parsing",
            benchmark="swebench",
            started_at="",
            model="openai/actor",
        ),
        dict(
            record_type="step",
            step_id="first",
            step_index=3,
            action_type="edit",
            timestamp="",
            action_content="edit wrong.py",
            observation="",
            raw_llm_output="hidden-text",
        ),
        dict(record_type="observation_update", step_id="first", observation="changed file"),
        dict(
            record_type="step",
            step_id="last",
            step_index=9,
            action_type="test",
            timestamp="",
            action_content="pytest",
            observation="failed",
        ),
        dict(record_type="finish", final_patch="excluded-patch", success=False),
    ]
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in records))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "llm:\n  agentracer:\n    mode: proxy\n    model: tiny\n    base_url: http://localhost/v1\n  act_agent:\n    model: openai/actor\n    base_url: http://localhost:8888/v1\n"
    )
    return path, cfg


def execute(path, dest, *args):
    at.main(["--trajectory", str(path), "--output", str(dest), *map(str, args)])
    return json.loads(dest.read_text())


def test_round_trip(sample, tmp_path, monkeypatch):
    path, cfg = sample
    api = MagicMock()
    client = api.return_value.__enter__.return_value
    client.models.list.return_value.data = [SimpleNamespace(id="tiny")]
    send = client.chat.completions.create
    send.return_value.model = "tiny"
    send.return_value.choices = [
        SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(
                content="<think>Edit the parser.</think><answer>act_agent|3</answer>"
            ),
        )
    ]
    monkeypatch.setattr(locator, "OpenAI", api)
    preview = execute(path, tmp_path / "preview", "--prompt-only")
    api.assert_not_called()
    payload = preview["messages"]
    assert (
        "changed file" in str(payload)
        and "excluded-patch" not in str(payload)
        and "hidden-text" not in str(payload)
    )
    assert [x["stepID"] for x in json.loads(payload[1]["content"])["trajectory"]] == [3, 9]
    ledger = tmp_path / "live"
    row = execute(path, ledger, "--config", cfg)
    assert send.call_args.kwargs["messages"] == payload and send.call_args.kwargs["model"] == "tiny"
    assert row["locate_reason"] == "Edit the parser." and row["error_step_id"] == "first"
    assert row["agentracer_identity"]["mode"] == "proxy"
    frozen = execute(path, tmp_path / "copy", "--frozen", ledger, "--config", cfg)
    assert row == frozen
    send.assert_called_once()
    meta, steps = TrajectoryRecorder.load(path)
    source = load_reusable_diagnoses([str(ledger)])["proj-1"]
    validate_reusable_diagnosis(
        source,
        task_id=meta.task_id,
        trajectory_id=meta.trajectory_id,
        steps=steps,
        requested_method="agenttracer",
    )
    cfg_dict = {"mode": "proxy", "model": "tiny", "base_url": "http://localhost/v1"}
    locator.verify(source, meta, steps, cfg_dict)
    for edit in [
        dict(locate_reason="tamper"),
        dict(ground_truth_assisted=True),
        dict(error_step_index=9),
        dict(feedback_method="agenttracer_v2"),
    ]:
        with pytest.raises(ValueError):
            locator.verify(dict(source, **edit), meta, steps, cfg_dict)
    with pytest.raises(ValueError):
        locator.verify(
            source,
            meta,
            steps,
            dict(cfg_dict, model="AgenTracer-8B", mode="checkpoint", weights_sha256="0" * 64),
        )
    steps[0].observation = "different"
    with pytest.raises(ValueError):
        locator.verify(source, meta, steps, cfg_dict)
    with pytest.raises(SystemExit):
        execute(path, ledger, "--config", cfg)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{}",
        "<think>x</think><answer>act_agent|99</answer>",
        "<think>x</think><answer>other|3</answer>",
        "<think>x</think><answer>act_agent|3</answer>" * 2,
    ],
)
def test_no_fallback(sample, raw):
    with pytest.raises(ValueError):
        locator.parse(raw, TrajectoryRecorder.load(sample[0])[1])


def test_no_substitution():
    for cfg in [
        {},
        dict(model="tiny", mode="checkpoint"),
        dict(model="AgenTracer-8B", mode="proxy"),
        dict(model="AgenTracer-8B", mode="checkpoint"),
    ]:
        with pytest.raises(ValueError):
            locator.identity(dict(cfg, base_url="http://localhost/v1"))


@pytest.mark.parametrize("success_at, count", [(1, 1), (2, 2), (None, 3)])
def test_native_feedback_uses_latest_failed_trace(sample, tmp_path, success_at, count):
    path, _ = sample
    calls = []

    def diagnose(meta, steps):
        calls.append(meta.trajectory_id)
        return SimpleNamespace(
            feedback=f"advice-{meta.trajectory_id}",
            error_step_id=steps[0].step_id,
            error_step_index=3,
        )

    def act(task, feedback):
        assert task == "proj-1" and feedback == "advice-" + calls[-1]
        dest = tmp_path / f"episode-{len(calls)}"
        dest.write_text(
            path.read_text().replace('"trajectory_id": "t"', f'"trajectory_id": "t{len(calls)}"')
        )
        return dest, len(calls) == success_at

    provider = SimpleNamespace(model="stand-in", analyze=diagnose)
    history = locator.feedback_rounds(path, provider, act)
    assert calls == ["t", "t1", "t2"][:count]
    assert len(history) == count
    assert history[-1]["resolved"] == (success_at is not None)


def test_real_checkpoint_contract_config():
    config = dict(
        mode="checkpoint",
        model="AgenTracer-8B",
        base_url="http://localhost/v1",
        weights_sha256="1a" * 32,
    )
    assert locator.identity(config)["mode"] == "checkpoint"
    with pytest.raises(ValueError):
        locator.identity(dict(config, proxy_format_constraint=True))


def test_wrong_actor_or_unfinished_trace(sample):
    meta, steps = TrajectoryRecorder.load(sample[0])
    locator.check_actor(meta, {"model": "actor"})
    with pytest.raises(ValueError):
        locator.check_actor(meta, {"model": "other"})
    meta.success = None
    with pytest.raises(ValueError):
        locator.messages(meta, steps)
    meta.success = False
    meta.total_steps = 3
    with pytest.raises(ValueError):
        locator.messages(meta, steps)


def test_checkpoint_server_ids_and_split_response(sample, monkeypatch):
    meta, steps = TrajectoryRecorder.load(sample[0])
    api = MagicMock()
    client = api.return_value.__enter__.return_value
    send = client.chat.completions.create
    monkeypatch.setattr(locator, "OpenAI", api)
    cfg = dict(
        mode="checkpoint",
        model="AgenTracer-8B",
        base_url="http://localhost/v1",
        weights_sha256="a1" * 32,
    )
    provider = locator.AgenTracerProvider(cfg)
    client.models.list.return_value.data = [SimpleNamespace(id="actor")]
    with pytest.raises(ValueError):
        provider.analyze(meta, steps)
    send.assert_not_called()
    client.models.list.return_value.data = [SimpleNamespace(id=cfg["model"])]
    send.return_value.choices = [
        SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(
                content="<answer>act_agent|9</answer>", reasoning_content="Check input."
            ),
        )
    ]
    send.return_value.model = "actor"
    with pytest.raises(ValueError):
        provider.analyze(meta, steps)
    send.return_value.model = cfg["model"]
    found = provider.analyze(meta, steps)
    assert found.error_step_index == 9 and found.feedback == "Check input."
    assert send.call_args.kwargs["model"] == cfg["model"]
    send.return_value.choices[0].finish_reason = "length"
    with pytest.raises(ValueError):
        provider.analyze(meta, steps)


def test_paper_episode_does_not_expose_grader_fields():
    from scripts.run_agentracer_feedback import public_task, tests as parse_tests

    task = dict(
        instance_id="p__r-7",
        repo="p/r",
        base_commit="c",
        problem_statement="issue",
        FAIL_TO_PASS=["secret"],
        PASS_TO_PASS=["secret"],
        patch="secret",
        test_patch="secret",
        hints_text="secret",
        previous_feedback="secret",
    )
    public = public_task(task, "use the fallback path")
    assert set(public) == {"repo", "base_commit", "instance_id", "problem_statement"}
    assert "secret" not in str(public)
    assert public["problem_statement"].endswith("use the fallback path")
    assert task["problem_statement"] == "issue"
    assert parse_tests('["abc"]') == parse_tests(["abc"]) == ["abc"]
    with pytest.raises(ValueError):
        parse_tests([None])
    with pytest.raises(ValueError):
        public_task(task, " ")


@pytest.mark.parametrize("limit", [0, 4, True, 1.2])
def test_iterative_budget(limit):
    with pytest.raises(ValueError):
        locator.feedback_rounds(None, None, None, max_rounds=limit)


def test_no_more_than_one_episode_when_diagnostic_only(sample, tmp_path):
    path, _ = sample
    attr = SimpleNamespace(feedback="explanation", error_step_id="first", error_step_index=3)
    tracer = SimpleNamespace(model="tiny", analyze=lambda *_: attr)

    def fresh(task_id, feedback):
        assert task_id == "proj-1" and feedback == "explanation"
        new = tmp_path / "another"
        new.write_text(
            path.read_text().replace('"trajectory_id": "t"', '"trajectory_id": "another"')
        )
        return new, False

    history = locator.feedback_rounds(path, tracer, fresh, max_rounds=1)
    assert len(history) == 1 and history[0]["episode"] == "another"


def test_bind_actual_unresolved_without_grader_leak(sample, tmp_path):
    from scripts.bind_swe_failure import bind

    path, _ = sample
    path.write_text(path.read_text().replace('"success": false', '"success": true'))
    original = path.read_bytes()
    report = tmp_path / "report.json"
    patch = tmp_path / "patch.diff"
    record = dict(
        resolved=False,
        patch_exists=True,
        patch_successfully_applied=True,
        tests_status=["hidden name"],
    )
    report.write_text(json.dumps({"proj-1": record}))
    patch.write_text("other")
    output = tmp_path / "failed.jsonl"
    with pytest.raises(ValueError):
        bind(path, report, output)
    patch.write_text("excluded-patch")
    for change in (
        dict(resolved=True),
        dict(resolved=None),
        dict(patch_successfully_applied=False),
    ):
        report.write_text(json.dumps({"proj-1": {**record, **change}}))
        with pytest.raises(ValueError):
            bind(path, report, output)
    report.write_text(json.dumps({"proj-1": record}))
    evidence = bind(path, report, output)
    meta, steps = TrajectoryRecorder.load(output)
    assert meta.success is False and evidence["session_completed"] is True
    assert path.read_bytes() == original
    assert "hidden name" not in output.read_text()
    assert "excluded-patch" not in str(locator.messages(meta, steps))
    with pytest.raises(FileExistsError):
        bind(path, report, output)
