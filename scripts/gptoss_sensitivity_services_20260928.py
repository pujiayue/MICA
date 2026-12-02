#!/usr/bin/env python3
"""Task-scoped GPTOSS replicas and real MI services; no production service edits."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import signal
import time
import urllib.request

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')
CODE = Path('/root/MICA/code_ready')
VENV = Path('/root/data/mica_runtime/venvs/vllm-server')
MODEL = '/root/data/gpt-oss-20b'


def specs():
    result = []
    for gpu in range(8):
        port = 8100 + gpu
        command = [str(VENV / 'bin/vllm'), 'serve', MODEL,
                   '--enable-auto-tool-choice', '--tool-call-parser', 'openai',
                   '--reasoning-parser', 'openai_gptoss', '--host', '127.0.0.1',
                   '--port', str(port), '--api-key', 'token-mica',
                   '--max-model-len', '131072', '--served-model-name', MODEL,
                   '--gpu-memory-utilization', '0.42' if gpu >= 6 else '0.85',
                   '--max-num-seqs', '2', '--enable-prefix-caching', '--seed', '20260727']
        result.append((f'act{gpu}', gpu, port, command))
    for mode, gpu, port in [('attention', 6, 8211), ('hidden_states', 7, 8212)]:
        command = [str(VENV / 'bin/python'), str(CODE / 'scripts/hookllm_server.py'),
                   '--mode', mode, '--port', str(port), '--model-path', MODEL,
                   '--gpu-memory-utilization', '0.42', '--max-model-len', '8192']
        command += ['--attention-config', 'auto'] if mode == 'attention' else ['--hidden-layers', '8,16,24']
        result.append((mode, gpu, port, command))
    return result


def main():
    service_dir = ROOT / 'services'
    service_dir.mkdir(parents=True, exist_ok=True)
    lock = (service_dir / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (service_dir / 'supervisor.pid').write_text(str(os.getpid()))
    processes, attempts = {}, {}
    running = True
    def stop(signum, frame):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while running:
        state = {}
        for name, gpu, port, command in specs():
            child = processes.get(name)
            if child is None or child.poll() is not None:
                if child is not None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                attempts[name] = attempts.get(name, 0) + 1
                if attempts[name] > 3:
                    state[name] = {'state': 'restart_limit', 'gpu': gpu, 'port': port}
                    continue
                cache = ROOT / 'runtime_cache' / name
                cache.mkdir(parents=True, exist_ok=True)
                temporary = Path('/root/data1/gs_tmp') / name
                temporary.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1',
                           VLLM_USE_V1='1', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                           VLLM_USE_AOT_COMPILE='0',
                           PYTHONPATH=str(CODE / 'third_party/vLLM-Hook/vllm_hook_plugins'),
                           LD_LIBRARY_PATH='/root/data/mica_runtime/conda/mica-py312/lib',
                           PATH=f'{VENV}/bin:/root/data/mica_runtime/bin:/usr/local/bin:/usr/bin:/bin',
                           TMPDIR=str(temporary), TRITON_CACHE_DIR=str(cache / 'triton'),
                           TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
                           VLLM_CACHE_ROOT=str(cache / 'vllm'))
                with (service_dir / f'{name}.log').open('a') as log:
                    child = subprocess.Popen(command, env=env, cwd=cache, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes[name] = child
                (service_dir / f'{name}.pid').write_text(str(child.pid))
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1) as response:
                    healthy = response.status == 200
            except Exception:
                healthy = False
            state[name] = {'pid': child.pid, 'gpu': gpu, 'port': port,
                           'healthy': healthy, 'attempts': attempts[name], 'alive': child.poll() is None}
        state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S %z')
        temporary_status = service_dir / 'status.tmp'
        temporary_status.write_text(json.dumps(state, indent=2) + '\n')
        temporary_status.replace(service_dir / 'status.json')
        time.sleep(20)
    for child in processes.values():
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


if __name__ == '__main__':
    main()
