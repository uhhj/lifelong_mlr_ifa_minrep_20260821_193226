"""Use the SDK guard's captured D25 environment for the successful inference worker."""
from pathlib import Path
import json
import os
import subprocess
import sys

station,run,out=map(Path,sys.argv[1:4])
env=dict(os.environ,PYTHONPATH='/usr/lib/python3/dist-packages',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
         TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
sdk=(station/'sdk_python').read_text().strip()
subprocess.run([sdk,'-B',str(out/'guard_launch.py'),str(station),str(out/'guard.json')],env=env,check=True)
receipt=json.loads((out/'guard.json').read_bytes())
key='B1-Train50-D25-20261209'
fixed=receipt[key]
assert not fixed['worker_pythonpath'] and fixed['inherited_environment_preserved']
assert receipt['I1-Train50-D35-20261208']['worker_pythonpath']==env['PYTHONPATH']
for mode in ('failed_control','fixed'):
    child_env=dict(env)
    if mode=='fixed':
        if fixed['worker_pythonpath'] is None:child_env.pop('PYTHONPATH',None)
        else:child_env['PYTHONPATH']=fixed['worker_pythonpath']
    proc=subprocess.run([fixed['python'],'-B',str(out/'infer_recording.py'),str(station),str(run),str(out),mode],env=child_env,check=True,timeout=80)
bad=json.loads((out/'failed_control.json').read_bytes());good=json.loads((out/'fixed.json').read_bytes())
assert (not bad['ok'] and 'equal_valued' in bad['error'] and bad['predictions']==0) and good['ok']
print('passed',flush=True)
