#!/usr/bin/env python3
"""Run agent-supplied checks in a local official image; no hidden test patch."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

def run(config_path, command):
 from swe_workspace import capture_patch_against_base
 cfg=json.loads(Path(config_path).read_text()); work=cfg['worktree']
 patch=capture_patch_against_base(work,cfg['base_commit'])
 with tempfile.TemporaryDirectory(prefix='mirca-agent-test-',dir=str(Path(config_path).parent)) as d:
  root=Path(d); context=root/'context'; context.mkdir(); artifacts=root/'artifacts'
  (context/'model.patch').write_text(patch)
  (context/'run.sh').write_text('#!/bin/bash\nset -uo pipefail\nmkdir -p /tmp/mirca-agent-check\nexec > /tmp/mirca-agent-check/output.txt 2>&1\ncd /testbed\ngit config --global --add safe.directory /testbed\ngit reset --hard '+shlex.quote(cfg['base_commit'])+' || exit 3\nif [ -s /tmp/model.patch ]; then git apply /tmp/model.patch || exit 4; fi\nsource /opt/miniconda3/etc/profile.d/conda.sh\nconda activate testbed || exit 5\nset +e\ntimeout --signal=TERM --kill-after=10s 600s bash -c '+shlex.quote(command)+'\nrc=$?\nprintf "%s\\n" "$rc" > /tmp/mirca-agent-check/exit_code\nexit 0\n')
  (context/'Dockerfile').write_text('ARG INSTANCE_IMAGE\nFROM ${INSTANCE_IMAGE} AS check\nUSER root\nCOPY model.patch /tmp/model.patch\nCOPY run.sh /tmp/run.sh\nRUN /bin/bash /tmp/run.sh\nFROM scratch\nCOPY --from=check /tmp/mirca-agent-check/ /\n')
  started=time.time(); container=''; env=dict(os.environ,DOCKER_HOST=cfg['docker_host'])
  try:
   # The daemon's runc-no-new-keyring runtime avoids the shared UID's full
   # session-key quota. BuildKit RUN bypasses that configured runtime.
   created=subprocess.run(['docker','create','--network=none','--entrypoint','/bin/bash',cfg['image'],'/tmp/run.sh'],capture_output=True,text=True,timeout=60,env=env)
   if created.returncode: raise RuntimeError(created.stderr)
   container=created.stdout.strip()
   for filename in ('model.patch','run.sh'):
    copied=subprocess.run(['docker','cp',str(context/filename),container+':/tmp/'+filename],capture_output=True,text=True,timeout=60,env=env)
    if copied.returncode: raise RuntimeError(copied.stderr)
   result=subprocess.run(['docker','start','-a',container],capture_output=True,text=True,timeout=750,env=env)
   artifacts.mkdir()
   copied=subprocess.run(['docker','cp',container+':/tmp/mirca-agent-check/.',str(artifacts)],capture_output=True,text=True,timeout=60,env=env)
   output=artifacts/'output.txt'; code=artifacts/'exit_code'
   if output.exists(): print(output.read_text(errors='replace'),end='')
   rc=int(code.read_text().strip()) if copied.returncode==0 and code.exists() else 125
   if rc==125: print('MIRCA_TEST_INFRASTRUCTURE_ERROR\n'+(result.stdout+result.stderr+copied.stderr)[-3000:])
  except (subprocess.TimeoutExpired,RuntimeError) as exc:
   print('MIRCA_TEST_INFRASTRUCTURE_ERROR:',str(exc)[-3000:]);rc=125
  finally:
   if container:
    subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=60,env=env)
  with (Path(config_path).parent/'agent_test_audit.jsonl').open('a') as f:
   f.write(json.dumps({'command':command,'image':cfg['image'],'base_commit':cfg['base_commit'],'patch_sha256':__import__('hashlib').sha256(patch.encode()).hexdigest(),'returncode':rc,'elapsed_s':time.time()-started,'hidden_test_patch_used':False})+'\n')
  return rc

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('command');a=p.parse_args()
 raise SystemExit(run(a.config,a.command))
