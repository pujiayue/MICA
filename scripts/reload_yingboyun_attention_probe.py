#!/usr/bin/env python3
"""Scoped maintenance: drain L2, reload only its attention hook, keep Act/eval."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

BASE = Path('/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917')
ROOT = BASE / 'l2_repaired_after_l3_20260917'
SERVICES = BASE / 'runtime_stack/runtime/services'


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().split(') ', 1)[1].split()[0] != 'Z'


def main():
    for arm in ('new_l2_agentracer', 'new_l2_llm_judge'):
        path = ROOT / arm
        assert (path / 'STOP_AFTER_CURRENT_CASE').exists(), 'missing maintenance marker'
        if alive(int((path / 'worker.pid').read_text())):
            print('WAITING_FOR_CASE_BOUNDARY', arm, flush=True)
            return 75
    pid = int((SERVICES / 'attention.pid').read_text())
    supervisor = int((BASE / 'runtime_stack/supervisor.pid').read_text())
    argv = [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
    env = dict(x.decode().split('=', 1) for x in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0') if b'=' in x)
    assert '/root/MICA/code_ready/scripts/hookllm_server.py' in argv
    assert argv[argv.index('--mode') + 1] == 'attention'
    assert argv[argv.index('--port') + 1] == '8011'
    assert env.get('CUDA_VISIBLE_DEVICES') == '1'
    assert os.getpgid(pid) == pid, 'unexpected service process group'
    assert b'supervise_yingboyun_gptoss_services.sh' in Path(f'/proc/{supervisor}/cmdline').read_bytes()
    # Prevent its all-stack watchdog from interpreting scoped maintenance as
    # failure. Cron/CPU eval and the loaded Act/hidden-state models stay alive.
    os.kill(supervisor, signal.SIGSTOP)
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(30):
            if not alive(pid):
                break
            time.sleep(1)
        if alive(pid):
            raise RuntimeError('attention service did not exit; no force kill performed')
        with (SERVICES / 'attention.log').open('ab') as log:
            process = subprocess.Popen(argv, env=env, cwd='/root/MICA/code_ready',
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        (SERVICES / 'attention.pid').write_text(str(process.pid) + '\n')
        print('RELOADING_ATTENTION', process.pid, flush=True)
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError('replacement attention service exited')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8011/health', timeout=1) as response:
                    health = json.load(response)
                assert health['probe'] == 'attention' and health['model_loaded']
                assert 'request_stats' in health
                print('ATTENTION_READY', json.dumps(health), flush=True)
                return 0
            except (OSError, ValueError):
                time.sleep(1)
        raise RuntimeError('replacement attention service readiness timeout')
    finally:
        os.kill(supervisor, signal.SIGCONT)


if __name__ == '__main__':
    raise SystemExit(main())
