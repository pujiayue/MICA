#!/usr/bin/python3
"""Recover an archived instance image immediately before its validation build.

An image inspected before waiting for a validation lane can disappear before
the actual build. This task-scoped CLI shim closes that transport race without
changing the frozen validator, Dockerfile, patch, tests, or model configuration.
All commands other than a guarded validation build execute the real CLI intact.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path('/root/data1/experiments/gptoss20b_lite_sensitivity_20260928')
RECORDS = Path('/root/data/swebench_lite_official_images/.agent_prebuild_oci/records')
REAL_DOCKER = '/usr/bin/docker'


def validation_image(args):
    if not args or args[0] != 'build':
        return None
    images = []
    for index, arg in enumerate(args):
        value = (args[index + 1] if arg == '--build-arg' and index + 1 < len(args)
                 else arg.removeprefix('--build-arg=') if arg.startswith('--build-arg=')
                 else '')
        if value.startswith('INSTANCE_IMAGE='):
            images.append(value.split('=', 1)[1])
    if not images:
        return None
    if len(set(images)) != 1 or not images[0]:
        raise ValueError('Conflicting or empty validation instance image')
    return images[0]


def archived_record(image, records=RECORDS):
    for record in records.glob('*.digest'):
        fields = record.read_text(errors='replace').split()
        if len(fields) >= 2 and fields[1] == image:
            return record.stem, fields[0]
    return None


def audit(payload):
    path = ROOT / 'runtime_cache/docker_transport_recovery.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(dict(payload, time=time.time()), ensure_ascii=False) + '\n').encode()
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def ensure_validation_image(image, *, run=subprocess.run, records=RECORDS, root=ROOT,
                            record_audit=audit):
    def present():
        return run([REAL_DOCKER, 'image', 'inspect', image], capture_output=True,
                   timeout=30).returncode == 0

    if present():
        return
    record = archived_record(image, records)
    if record is None:
        raise RuntimeError('Missing validation image has no matching durable record: ' + image)
    instance_id, digest = record
    tag = image.split(':', 1)[1]
    marker = '-sweb.eval.x86_64.'
    if not image.startswith('ghcr.io/openhands/eval-agent-server:') or marker not in tag:
        raise RuntimeError('Refuse an unrecognized archived validation image')
    select_dir = root / 'runtime_cache/validation_restore_select'
    select_dir.mkdir(parents=True, exist_ok=True)
    fd, selected = tempfile.mkstemp(prefix='restore-', suffix='.txt', dir=select_dir)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(instance_id + '\n')
        env = os.environ.copy()
        env.update(ROOT=str(root / 'code'), IMAGE_TAG_PREFIX=tag.split(marker, 1)[0],
                   RESTORE_MANAGE_LOCKS='0', RESTORE_BLOCK_ACTIVE_RUNTIME='0')
        # The Python validator already owns the runtime lane. The restoration
        # helper must retain its separate docker-operation.lock, not relock
        # that same runtime lane. Its nested Docker calls bypass this shim.
        env['PATH'] = '/usr/bin:/bin:' + env.get('PATH', '')
        start = time.time()
        result = run(['/bin/bash', str(root / 'code/scripts/persist_swebench_lite_agent_images.sh'),
                      'restore', selected, '1'], env=env, capture_output=True,
                     text=True, timeout=3600)
        restored = present()
        record_audit({'event': 'validation_image_recheck', 'instance_id': instance_id,
                      'image': image, 'archived_digest': digest, 'restore_rc': result.returncode,
                      'restored': restored, 'elapsed_s': round(time.time() - start, 3)})
        if not restored:
            raise RuntimeError('Durable validation image restoration failed: ' + image)
    finally:
        Path(selected).unlink(missing_ok=True)


def main():
    args = sys.argv[1:]
    if os.environ.get('MICA_VALIDATION_IMAGE_RECHECK') == '1':
        try:
            image = validation_image(args)
            if image:
                ensure_validation_image(image)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print('MICA_VALIDATION_IMAGE_RECHECK_ERROR: ' + str(exc), file=sys.stderr)
            return 125  # Infrastructure error; never a valid unresolved result.
    os.execv(REAL_DOCKER, [REAL_DOCKER, *args])
    return 125


if __name__ == '__main__':
    sys.exit(main())
