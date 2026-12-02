#!/usr/bin/env python3
"""Test, hash-lock, and arm the L3 -> repaired L2 queue (does not stop L3)."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
BASE = Path("/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917")
ROOT = BASE / "l2_repaired_after_l3_20260917"
FILES = [
    "scripts/l2_disjoint_lanes.py", "tests/test_l2_disjoint_lanes.py",
    "scripts/supervise_yingboyun_gptoss_services.sh",
    "scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh",
    "scripts/launch_qwen35_4b_new_l1_shard.sh", "scripts/launch_qwen35_4b_new_online_arms.sh",
    "scripts/launch_qwen35_4b_new_l1_agentracer_tail.sh",
    "scripts/hookllm_server.py", "tests/test_hook_probe_efficiency.py",
    "mica/act_agent/tool_name_compat.py",
    "mica/evaluation/three_layer_scheduler.py", "mica/evaluation/new_l2_live_runtime.py",
    "mica/evaluation/new_method_entry.py", "mica/evaluation/dual_agent_runner.py",
    "mica/evaluation/online_locator.py", "mica/evaluation/sdk_tool_checkpoint.py",
    "mica/evaluation/workspace_checkpoint.py", "mica/evaluation/localized_redo.py",
    "scripts/run_new_l2_swe_lite.py", "scripts/launch_gptoss20b_new_online_arms.sh",
    "scripts/yingboyun_l2_repaired_handoff.py", "scripts/prepare_repaired_l2_release.py",
    "scripts/supervise_yingboyun_two_model_new_mica_sequence.py",
    "tests/test_l2_repaired_protocol.py",
    "tests/test_repaired_l2_handoff.py",
]
TESTS = ["test_l2_disjoint_lanes.py", "test_hook_probe_efficiency.py", "test_l2_repaired_protocol.py", "test_three_layer_scheduler.py",
         "test_transactional_checkpoint.py", "test_new_method_entry.py",
         "test_l3_pre_case_deployment.py", "test_workspace_checkpoint.py",
         "test_repaired_l2_handoff.py"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    hashes = {name: sha(CODE/name) for name in FILES}
    log = ROOT/"release_tests.log"
    with log.open("w") as handle:
        result = subprocess.run([sys.executable,"-m","pytest","-q","--tb=short","--show-capture=no",
                                 *["tests/"+t for t in TESTS]], cwd=CODE, stdout=handle,
                                stderr=subprocess.STDOUT, env={**os.environ,"LITELLM_LOCAL_MODEL_COST_MAP":"true"})
    if result.returncode:
        raise SystemExit(f"release blocked: tests failed; {log}")
    if hashes != {name: sha(CODE/name) for name in FILES}:
        raise SystemExit("release blocked: code changed during tests")
    config = (BASE/"runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml").read_bytes()
    frozen_config = ROOT/"runtime_config.yaml"
    if frozen_config.exists() and frozen_config.read_bytes()!=config:
        raise SystemExit("release blocked: config differs from frozen run")
    frozen_config.write_bytes(config)
    manifest = json.loads((ROOT/"calibration/frozen_multisignal_gate.json").read_text())
    assert manifest["repair_revision"]=="v2" and manifest["max_strong_interventions"]==10
    assert manifest["heldout_test_observation_count"]==0
    release = {"revision":"l2_repaired_v2", "tests_passed":True,
        "tested_at":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"test_log":str(log),
        "code_sha256":hashes,"config_sha256":sha(frozen_config),
        "calibration_sha256":sha(ROOT/"calibration/frozen_multisignal_gate.json"),
        "scope":"GPTOSS SWE-Lite test150, two independent locator arms, unchanged frozen MI/skills",
        "tests_are_engineering_canaries_not_benchmark_results":True}
    temp=ROOT/".READY.tmp.json"
    temp.write_text(json.dumps(release,indent=2,sort_keys=True)+"\n")
    temp.replace(ROOT/"READY.json")
    (ROOT/"REQUESTED.json").write_text(json.dumps({"revision":"l2_repaired_v2",
        "start_after":"L3 150/150 generation; do not wait for CPU eval",
        "preserve_historical_results":True},indent=2)+"\n")
    print("VERIFIED_AND_ARMED", ROOT/"READY.json")
    print(log.read_text().splitlines()[-1])


if __name__ == "__main__":
    main()
