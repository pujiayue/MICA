"""L3 is the unchanged pre-case algorithm, not L2 + terminal L1.

Two independent Act replicas, two disjoint task lanes per replica. Every lane
owns its journal; only the supervisor merges predictions. No MI services start.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request


REVISION = "l3_pre_case_unchanged_user_confirmed_20260917"
VLLM = "/root/data/mica_runtime/venvs/vllm-server/bin/vllm"


def frozen_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"refusing to change frozen L3 artifact: {path}")
    else:
        path.write_text(text)


def healthy(port: int, model: str) -> bool:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer token-mica"},
        )
        with urllib.request.urlopen(req, timeout=3) as response:
            return {x['id'] for x in json.load(response)['data']} == {model}
    except Exception:
        return False


def server_command(model: str, port: int) -> list[str]:
    cmd = [VLLM, "serve", model, "--enable-auto-tool-choice",
           "--host", "127.0.0.1", "--port", str(port),
           "--api-key", "token-mica", "--max-model-len", "131072",
           "--served-model-name", model, "--gpu-memory-utilization", "0.85",
           "--max-num-seqs", "2", "--enable-prefix-caching", "--seed", "20260727"]
    if "gpt-oss" in model.lower():
        return cmd + ["--tool-call-parser", "openai", "--reasoning-parser", "openai_gptoss"]
    return cmd + ["--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
                  "--language-model-only", "--mamba-cache-mode", "align"]


def stop_services(s, base: Path) -> bool:
    """Terminate only service groups this L3 manager owns, never an arbitrary PID."""
    pending = False
    for gpu in (0, 1):
        pid_file = base / f"l3_pre_case/services/gpu{gpu}.pid"
        if not s.pid_alive(pid_file):
            continue
        pid = int(pid_file.read_text())
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        if "vllm" not in raw or " serve " not in raw or f"--port {8000+gpu}" not in raw:
            raise RuntimeError(f"unexpected L3 service PID {pid}: refusing termination")
        os.killpg(pid, signal.SIGTERM) if os.getpgid(pid) == pid else os.kill(pid, signal.SIGTERM)
        pending = True
    return not pending


def prepare(base: Path, model_token: str, trained: Path, select: Path, config_path: Path):
    import yaml
    from run_formal_mica_online_swe_20260826 import build_l3

    root = base / "l3_pre_case"
    for backend in ('agentracer', 'llmjudge'):
        old = base / f'new_l3_{backend}'
        if old.is_dir():
            frozen_write(old/'RETIRED_NOT_L3.json', json.dumps({
                'status':'retired_protocol_mismatch', 'excluded_from_L3':True,
                'reason':'User confirms L3 remains pre-case-only; these were L2+L1 composed runs',
                'original_results_preserved':True,
            }, indent=2, sort_keys=True)+'\n')
    selected = select.read_text().split()
    if len(selected) != 150 or len(set(selected)) != 150:
        raise RuntimeError("L3 requires the full frozen test150, without duplicates")
    injector = build_l3(trained)  # verifies frozen manifest and content hash
    manifest = json.loads((trained / "l1_experience/frozen_manifest.json").read_text())
    if set(manifest.get("source_task_ids", [])) & set(selected):
        raise RuntimeError("L3 experience source/test overlap")
    cfg = yaml.safe_load(config_path.read_text())
    act = cfg['llm']['act_agent']
    model = str(act['model']).removeprefix('openai/')
    identity = {
        "method_id": "L3", "protocol_revision": REVISION,
        "algorithm": "frozen_experience_pre_case", "model_id": model_token,
        "expected_count": 150, "online_mi": False, "locator": None,
        "rewind": False, "test_time_evolution": False,
        "historical_results_reused": False, "lanes": 4, "gpu_replicas": 2,
        "library_sha256": manifest['library_sha256'],
        "experience_count": manifest['experience_count'],
        "select_sha256": hashlib.sha256(select.read_bytes()).hexdigest(),
        "act_config": {k:v for k,v in act.items() if k not in {'api_key','base_url'}},
        "max_experiences": injector._max_experiences,
        "max_prefix_chars": injector._max_chars,
    }
    frozen_write(root/'METHOD_IDENTITY.json', json.dumps(identity, indent=2, sort_keys=True)+'\n')
    for lane in range(4):
        frozen_write(root/f'lane{lane}/select.txt', '\n'.join(selected[lane::4])+'\n')
        copied = json.loads(json.dumps(cfg))
        copied['llm']['act_agent']['base_url'] = f'http://127.0.0.1:{8000+lane%2}/v1'
        # No other model or generation setting changes across lanes.
        frozen_write(root/f'lane{lane}/config.yaml', yaml.safe_dump(copied, sort_keys=True))
    return model, selected


def ensure(s, base: Path, model_token: str, trained: Path, select: Path, config: Path) -> bool:
    root = base / 'l3_pre_case'
    evaluation = root / 'evaluation'
    if (evaluation/'OFFICIAL_COMPLETE').is_file():
        return True
    # YAML/frozen-library validation runs with the experiment environment, not
    # the system-python -S used by cron.
    if not s.call([s.PY, str(s.CODE/'scripts/yingboyun_l3_pre_case.py'),
                   '--prepare', str(base), model_token, str(trained), str(select), str(config)],
                  root/'prepare.log'):
        s.set_status(f'{model_token}_l3_preflight', 'L3 frozen artifact/config validation failed; no launch')
        return False
    identity = json.loads((root/'METHOD_IDENTITY.json').read_text())
    model = str(identity['act_config']['model']).removeprefix('openai/')
    selected = s.ids(select)
    all_rows = {}
    for lane in range(4):
        lane_ids = set(s.ids(root/f'lane{lane}/select.txt'))
        for task, row in s.latest(root/f'lane{lane}/generation/results.jsonl').items():
            if task not in lane_ids or task in all_rows:
                raise RuntimeError('L3 lane ownership violated')
            if row.get('generation_complete') is True:
                if row.get('l2_interventions') or row.get('online_mi_enabled') is not False:
                    raise RuntimeError('L3 unexpectedly ran online intervention')
                all_rows[task] = row
    prediction_model = f'{model_token}-l3-pre-case-test150-20260917'
    if len(all_rows) == 150:
        pred_root = root/'predictions'
        out = pred_root/prediction_model/'predictions.jsonl'
        text = ''.join(json.dumps({'instance_id':task, 'model_patch':all_rows[task].get('final_patch') or '',
                                  'model_name_or_path':prediction_model})+'\n' for task in selected)
        frozen_write(out, text)
        s.start_eval(select, pred_root, evaluation, [prediction_model])
        s.set_status(f'{model_token}_l3_official_eval', 'L3 150/150 generated; CPU official eval running')
        return False
    ready = True
    for gpu in (0, 1):
        port = 8000+gpu
        health_path = root/f'services/gpu{gpu}.health.json'
        if not healthy(port, model):
            health_path.parent.mkdir(parents=True, exist_ok=True)
            health = json.loads(health_path.read_text()) if health_path.exists() else {}
            since = float(health.get('unhealthy_since') or time.time())
            health_path.write_text(json.dumps({'unhealthy_since':since, 'checked_at':time.time()}))
            pid_path = root/f'services/gpu{gpu}.pid'
            if s.pid_alive(pid_path) and time.time()-since > 600:
                pid = int(pid_path.read_text())
                command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
                if 'vllm' not in command or f'--port {port}' not in command or os.getpgid(pid)!=pid:
                    raise RuntimeError('refusing to restart unowned L3 model service')
                s.note(f'L3 service watchdog: port={port} unhealthy for >600s; restarting owned group {pid}')
                os.killpg(pid, signal.SIGTERM)
            s.spawn(root/f'services/gpu{gpu}.pid', root/f'services/gpu{gpu}.log',
                    server_command(model, port), env={
                        'CUDA_VISIBLE_DEVICES':str(gpu), 'HF_HUB_OFFLINE':'1',
                        'TRANSFORMERS_OFFLINE':'1',
                        'LD_LIBRARY_PATH':'/root/data/mica_runtime/conda/mica-py312/lib',
                        'PATH':str(Path(VLLM).parent)+':'+os.environ.get('PATH',''),
                    })
            ready = False
        else:
            health_path.parent.mkdir(parents=True, exist_ok=True)
            health_path.write_text(json.dumps({'unhealthy_since':None, 'checked_at':time.time()}))
    if not ready:
        s.set_status(f'{model_token}_l3_services', 'Starting two Act replicas; no MI/locator services')
        return False
    sockets = list(Path('/var/ebcloud').glob('**/dind/docker.sock'))
    if not sockets:
        s.set_status(f'{model_token}_l3_dind', 'Waiting for audited DinD socket; no docker run required')
        return False
    host = 'unix://'+str(sockets[0])
    for lane in range(4):
        lane_root = root/f'lane{lane}'
        lane_ids = set(s.ids(lane_root/'select.txt'))
        if lane_ids <= set(all_rows):
            continue
        pid_file = lane_root/'worker.pid'
        log_file = lane_root/'worker.log'
        if s.pid_alive(pid_file) and log_file.exists() and time.time()-log_file.stat().st_mtime > 900:
            pid = int(pid_file.read_text())
            env = Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
            if f'MICA_PROTOCOL_REVISION={REVISION}'.encode() not in env:
                raise RuntimeError('refusing to restart unowned stale worker PID')
            if os.getpgid(pid) != pid:
                raise RuntimeError('L3 worker has unexpected process-group ownership')
            s.note(f'L3 watchdog: lane={lane}, pid={pid}, no log activity for >900s; preserving journal and restarting')
            os.killpg(pid, signal.SIGTERM)
            continue
        s.spawn(lane_root/'worker.pid', lane_root/'worker.log', [
            s.PY, str(s.CODE/'scripts/run_formal_mica_online_swe_20260826.py'),
            '--method', 'L3', '--dataset', 'swe_lite', '--config', str(lane_root/'config.yaml'),
            '--select', str(lane_root/'select.txt'), '--tasks',
            str(s.CODE/'integrations/openhands-benchmarks/swebench_lite_tasks_local.json'),
            '--output-dir', str(lane_root/'generation'), '--model-name', prediction_model,
        ], env={
            'MICA_TRAIN_ROOT': str(trained.parent), 'DOCKER_HOST':host,
            'MICA_AUDITED_DOCKER_HOSTS':host, 'DOCKER_API_VERSION':'1.45',
            'MICA_AGENT_OCI_RECORD_ROOT':'/root/data/swebench_lite_official_images/.agent_prebuild_oci/records',
            'MICA_AUTO_RESTORE_AGENT_IMAGE':'1', 'MICA_DIRECT_OCI_TESTBED':'1',
            'MICA_DIND_RUNTIME_LOCK':'/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock',
            'MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE':'1', 'MICA_BUILDKIT_ONLY':'1',
            'MICA_PROTOCOL_REVISION':REVISION, 'MICA_ACT_PHYSICAL_GPUS':str(lane%2),
            'MICA_SERVING_TP_SIZE':'1', 'MICA_SERVING_PRECISION':'mxfp4' if model_token=='gptoss20b' else 'bfloat16',
            'HF_DATASETS_OFFLINE':'1', 'PIP_NO_INDEX':'1', 'UV_OFFLINE':'1',
            'PYTHONPATH':str(s.CODE), 'LITELLM_LOCAL_MODEL_COST_MAP':'true',
            'PAGER':'cat', 'GIT_PAGER':'cat', 'SYSTEMD_PAGER':'cat',
        })
    s.set_status(f'{model_token}_l3_pre_case',
                 f'{len(all_rows)}/150 generated; GPU0 lanes 0/2; GPU1 lanes 1/3; MI disabled')
    return False


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 7 or sys.argv[1] != '--prepare':
        raise SystemExit('usage: --prepare BASE MODEL TRAINED SELECT CONFIG')
    prepare(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
