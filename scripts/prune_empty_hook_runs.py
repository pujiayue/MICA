#!/usr/bin/env python3
"""Remove only stale, empty UUID hook directories; never unlink evidence."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import fcntl

UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')


def prune(root, min_age=600, apply=False):
    root = Path(root)
    assert min_age >= 600, 'protect newly created/in-flight hook directories'
    if root.is_symlink() or not root.is_dir():
        return {'root': str(root), 'skipped': 'missing_or_symlink'}
    current = root / 'RUN_ID.txt'
    # Preserve every explicitly listed run, even if its files are not yet saved.
    protected = set(current.read_text().splitlines()) if current.is_file() else set()
    cutoff = time.time() - min_age
    candidates = removed = 0
    for run in root.iterdir():
        if (not UUID.fullmatch(run.name) or run.name in protected
                or run.is_symlink() or not run.is_dir() or run.stat().st_mtime > cutoff):
            continue
        # Snapshot ages before rmdir changes the parent directory's mtime.
        stale = [Path(directory) for directory, _, files in os.walk(run, topdown=False, followlinks=False)
                 if not files and not Path(directory).is_symlink()
                 and Path(directory).stat().st_mtime <= cutoff]
        for path in stale:
            candidates += 1
            if apply:
                try:
                    path.rmdir()  # Atomic: fails if any evidence/child exists.
                    removed += 1
                except OSError:
                    pass
    return {'root': str(root), 'candidate_directories': candidates,
            'removed_empty_directories': removed, 'apply': apply}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    with open('/tmp/mica_empty_hook_prune.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for mode in ('attention', 'hidden_states'):
            print(json.dumps(prune('/tmp/mica_hooks_' + mode, apply=args.apply)), flush=True)


if __name__ == '__main__':
    main()
