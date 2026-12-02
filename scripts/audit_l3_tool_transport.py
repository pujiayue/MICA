"""Reopen only journal rows with explicit registered-tool dispatch corruption.

Run while the four L3 worker lanes are stopped. Preserve their full journals
and logs, append an infrastructure invalidation, and never turn a model's
genuine empty patch into an infrastructure retry merely because it is empty.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time


def affected_cases(log: str) -> set[str]:
    blocks = re.split(r'^\[\d+/\d+\] L3 swe_lite (\S+)\s*$', log, flags=re.M)
    affected = set()
    for i in range(1, len(blocks), 2):
        if re.search(r"Tool '[A-Za-z0-9_]+<\|channel\|>(?:commentary|analysis|final)' not found", blocks[i+1]):
            affected.add(blocks[i])
    return affected


def audit(root: Path):
    stamp = time.strftime('%Y%m%dT%H%M%S')
    archive = root/'transport_repairs'/stamp
    archive.mkdir(parents=True)
    report = []
    for lane in range(4):
        lane_root = root/f'lane{lane}'
        log_path = lane_root/'worker.log'
        journal = lane_root/'generation/results.jsonl'
        bad = affected_cases(log_path.read_text(errors='replace'))
        if not journal.exists():
            continue
        raw = journal.read_bytes()
        saved = archive/f'lane{lane}'
        saved.mkdir()
        shutil.copy2(journal, saved/'results.jsonl')
        shutil.copy2(log_path, saved/'worker.log')
        rows = {r['task_id']:r for r in (json.loads(line) for line in raw.decode().splitlines())}
        reopened = []
        with journal.open('a') as handle:
            for task in sorted(bad & set(rows)):
                row = rows[task]
                if row.get('transport_revision') == 'harmony_registered_tool_name_v1':
                    continue
                row = dict(row, generation_complete=False,
                           infrastructure_error='confirmed_harmony_tool_name_dispatch_corruption',
                           audit_original_journal=str(saved/'results.jsonl'))
                handle.write(json.dumps(row)+'\n')
                reopened.append(task)
        report.append({'lane':lane, 'reopened':reopened,
                       'original_journal_sha256':hashlib.sha256(raw).hexdigest()})
    (archive/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'archive':str(archive), 'report':report}, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    audit(p.parse_args().root)
