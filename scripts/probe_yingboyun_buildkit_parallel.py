#!/usr/bin/env python3
"""Non-mutating image-cache canary for two concurrent BuildKit sessions.

Only builds ephemeral stages and exports probe artifacts to a new data1
directory. No image pulls, tags, pruning, container runs or daemon restarts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    socket = next(Path('/var/ebcloud').glob('*/dind/docker.sock'))
    env = dict(os.environ, DOCKER_HOST=f'unix://{socket}', DOCKER_API_VERSION='1.45', DOCKER_BUILDKIT='1')
    checked = subprocess.run(['docker', 'image', 'inspect', args.image], env=env,
                             capture_output=True, text=True, timeout=20)
    assert checked.returncode == 0, 'canary must use an already cached image'
    root = Path('/root/data1/monitoring/yingboyun_gpu_watchdog') / ('buildkit_parallel_' + time.strftime('%Y%m%dT%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    context = root / 'context'
    context.mkdir()
    (context / 'Dockerfile').write_text(
        'ARG IMAGE\nFROM ${IMAGE} AS probe\nUSER root\nARG SLOT\n'
        'RUN sleep 4 && mkdir -p /tmp/mica-parallel-probe && touch /tmp/mica-parallel-probe/ok_${SLOT}\n'
        'FROM scratch\nCOPY --from=probe /tmp/mica-parallel-probe/ /\n')

    def probe(slot):
        artifacts = root / f'artifacts{slot}'
        log = root / f'build{slot}.log'
        start = time.time()
        with log.open('w') as stream:
            result = subprocess.run(['docker', 'build', '--no-cache', '--network=host', '--progress=plain',
                '--build-arg', f'IMAGE={args.image}', '--build-arg', f'SLOT={slot}',
                '--output', f'type=local,dest={artifacts}', str(context)],
                env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        return {'slot': slot, 'started_at': start, 'finished_at': time.time(),
                'returncode': result.returncode, 'artifact_present': (artifacts / f'ok_{slot}').exists(),
                'log': str(log)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(probe, [1, 2]))
    report = {'image': args.image, 'probes': rows,
              'both_passed': all(r['returncode'] == 0 and r['artifact_present'] for r in rows),
              'overlap_seconds': max(0, min(r['finished_at'] for r in rows) - max(r['started_at'] for r in rows))}
    (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['both_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
