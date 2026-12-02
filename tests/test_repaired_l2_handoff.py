import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest


def load_handoff_module():
    path = Path(__file__).resolve().parents[1]/"scripts/yingboyun_l2_repaired_handoff.py"
    spec = importlib.util.spec_from_file_location("handoff_reason_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def test_worker_restart_reason_detects_lustre_lock_without_shortening_test_budget():
    module = load_handoff_module()
    assert module.worker_restart_reason(299, "ldlm_flock_completion_ast") is None
    assert module.worker_restart_reason(300, "ldlm_flock_completion_ast") == (
        "shared_storage_lock_wait_over_5_minutes"
    )
    assert module.worker_restart_reason(1800, "hrtimer_nanosleep") is None
    assert module.worker_restart_reason(2700, "hrtimer_nanosleep") == (
        "worker_log_silent_over_45_minutes"
    )


@pytest.mark.parametrize("generated, released, finished, expected", [
    (False, True, False, "l3_only"),
    (True, False, False, "waiting"),
    (True, True, False, "launch"),
    (True, True, True, "eval"),
])
def test_handoff_does_not_start_early_or_repeat_finished_generation(
    tmp_path, monkeypatch, generated, released, finished, expected
):
    path = Path(__file__).resolve().parents[1]/"scripts/yingboyun_l2_repaired_handoff.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec=importlib.util.spec_from_file_location("handoff_test",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events=[]
    for name in ("dual_agent_runner.py", "new_l2_live_runtime.py", "three_layer_scheduler.py"):
        file=tmp_path/"mica/evaluation"/name
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text("synthetic source")
    monkeypatch.setitem(sys.modules,"yingboyun_l3_pre_case",SimpleNamespace(
        ensure=lambda *a:events.append("l3"), stop_services=lambda *a:events.append("stop") or True))
    monkeypatch.setattr(module,"verified_release",lambda *a:released)
    monkeypatch.setattr(module,"prepare_lanes",lambda *a:True)
    monkeypatch.setattr(module,"merge_lanes",lambda *a:None)
    monkeypatch.setattr(module,"dual_gpu_ready",lambda:True)
    selected=[f"case-{i}" for i in range(150)]
    if generated:
        pred=tmp_path/"l3_pre_case/predictions/gptoss20b-l3-pre-case-test150-20260917/predictions.jsonl"
        pred.parent.mkdir(parents=True)
        pred.write_text("\n".join(json.dumps({"instance_id":case}) for case in selected))
    s=SimpleNamespace(GBASE=tmp_path,GTRAIN=tmp_path,ALL150=tmp_path/"test150.txt",CODE=tmp_path,
        ids=lambda _:selected, l2_count=lambda _:150 if finished else 0,
        set_status=lambda *a:events.append(a[0]), pid_alive=lambda _:False,
        ensure_gpt_stack=lambda:events.append("stack"),service_ports_ready=lambda:True,
        call=lambda command,*a:events.append(("launch",command)),
        stage_l2_predictions=lambda *a:(tmp_path/"pred",tmp_path/"eval"),
        start_eval=lambda *a:events.append("eval"))
    module.ensure_repaired_sequence(s)
    if expected in {"l3_only","waiting"}:
        assert "stop" not in events and "stack" not in events
    elif expected=="launch":
        launch=next(e for e in events if isinstance(e,tuple))
        assert "L2_PROTOCOL_REVISION=l2_repaired_v2" in launch[1]
        assert events.index("l3")<events.index("stop")<events.index("stack")
    else:
        assert "eval" in events and "stack" not in events and "stop" not in events


def test_qwen_starts_while_repaired_l2_cpu_eval_continues(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1]/"scripts/yingboyun_l2_repaired_handoff.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("parallel_eval_handoff_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []
    selected = [f"case-{i}" for i in range(150)]
    pred = (
        tmp_path / "l3_pre_case/predictions/"
        "gptoss20b-l3-pre-case-test150-20260917/predictions.jsonl"
    )
    pred.parent.mkdir(parents=True)
    pred.write_text(
        "\n".join(json.dumps({"instance_id": case}) for case in selected)
    )
    marker = tmp_path / "l3_pre_case/evaluation/OFFICIAL_COMPLETE"
    marker.parent.mkdir(parents=True)
    marker.touch()
    monkeypatch.setitem(
        sys.modules, "yingboyun_l3_pre_case",
        SimpleNamespace(ensure=lambda *a: None, stop_services=lambda *a: True),
    )
    monkeypatch.setattr(module, "verified_release", lambda *a: True)
    monkeypatch.setattr(module, "prepare_lanes", lambda *a: True)
    monkeypatch.setattr(module, "merge_lanes", lambda *a: None)
    evaluation = tmp_path / "repaired_l2_eval"
    s = SimpleNamespace(
        GBASE=tmp_path, GTRAIN=tmp_path, ALL150=tmp_path/"test150.txt",
        CODE=tmp_path, ids=lambda _: selected, l2_count=lambda _: 150,
        stage_l2_predictions=lambda *a: (tmp_path/"pred", evaluation),
        start_eval=lambda *a: events.append("l2_eval_started"),
        run_qwen_sequence=lambda *a: events.append("qwen_started") or 0,
        note=lambda message: events.append(message),
        set_status=lambda *a: events.append(a[0]),
    )
    module.ensure_repaired_sequence(s)
    assert "l2_eval_started" in events
    assert "qwen_started" in events
    assert not (evaluation / "OFFICIAL_COMPLETE").exists()


def test_qwen_l1_launcher_uses_supervisor_agentracer_artifact_slug():
    root = Path(__file__).resolve().parents[1]
    supervisor = (
        root / "scripts/supervise_yingboyun_two_model_new_mica_sequence.py"
    ).read_text()
    launcher = (root / "scripts/launch_qwen35_4b_new_l1_shard.sh").read_text()
    assert '("agentracer", "llmjudge")' in supervisor
    assert '"$BACKEND" == agentracer' in launcher
    assert '"$BACKEND" == agenttracer' not in launcher


def test_qwen_l1_stall_watchdog_preserves_long_but_bounded_tests():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/supervise_yingboyun_two_model_new_mica_sequence.py"
    )
    spec = importlib.util.spec_from_file_location("qwen_l1_watchdog_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.qwen_l1_worker_restart_reason(2699) is None
    assert module.qwen_l1_worker_restart_reason(2700) == (
        "worker_log_silent_over_45_minutes"
    )


def test_qwen_l1_balances_one_llmjudge_shard_onto_idle_gpu0_replica():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts/launch_qwen35_4b_new_l1_shard.sh").read_text()
    supervisor = (
        root / "scripts/supervise_yingboyun_two_model_new_mica_sequence.py"
    ).read_text()
    assert 'llmjudge_gpu0_runtime_config.yaml' in launcher
    assert '[[ "$LANE" == 0 ]]' in launcher
    assert 'ACT_PHYSICAL_GPU=0' in launcher
    assert 'llmjudge_gpu0_runtime_config.yaml' in supervisor


def load_sequence_supervisor():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/supervise_yingboyun_two_model_new_mica_sequence.py"
    )
    spec = importlib.util.spec_from_file_location("sequence_supervisor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qwen_l1_completed_shard_is_terminal_even_when_unresolved(tmp_path):
    module = load_sequence_supervisor()
    tasks = tmp_path / "tasks.json"
    ledger = tmp_path / "results.jsonl"
    tasks.write_text(json.dumps(["case-a", "case-b"]))
    ledger.write_text(json.dumps({"task_id": "case-a", "final_success": False}) + "\n")
    assert not module.task_ledger_complete(tasks, ledger)
    with ledger.open("a") as handle:
        handle.write(json.dumps({"task_id": "case-b", "final_success": False}) + "\n")
    assert module.task_ledger_complete(tasks, ledger)


@pytest.mark.parametrize(
    "command, expected",
    [
        ("mica_worker_pytest-dev__pytest-7168", False),
        ("pytest -q tests/test_unit.py", True),
        ("/venv/bin/py.test tests/test_unit.py", True),
        ("python -m pytest -q", True),
        ("python runtests.py annotations.tests", True),
    ],
)
def test_managed_test_detection_does_not_match_benchmark_task_names(
    command, expected
):
    module = load_sequence_supervisor()
    assert module.is_test_process_command(command) is expected


def test_qwen_agentracer_tail_launcher_preserves_paired_l1_contract():
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts/launch_qwen35_4b_new_l1_agentracer_tail.sh"
    ).read_text()
    for required in (
        "--act-max-iterations 500",
        "--rewind-temperature 1.0",
        "--validation-protocol official_testspec_buildkit_v2",
        "--locator tracerv2",
        "--method-contract L1-AgentTracer",
        "--reuse-localizations-from",
        "--mi-calibration",
        "--require-faiss-skills",
        "--freeze-skills",
    ):
        assert required in launcher
    assert "agentracer_gpu1_runtime_config.yaml" in launcher
    assert 'MICA_ACT_PHYSICAL_GPUS="$ACT_PHYSICAL_GPU"' in launcher
