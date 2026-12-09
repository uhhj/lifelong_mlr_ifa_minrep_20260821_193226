"""Create a staged B1 profile alongside all existing station entries."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replace_once(path, old, new):
    source=path.read_text()
    assert source.count(old)==1
    path.write_text(source.replace(old,new))


def main(stage, run):
    p = stage/'profiles.json'
    profiles = read(p)
    lock = read(run/'evaluation/selection.json')
    meta = read(run/'cache/metadata.json')
    pre = read(run/'preflight.json')
    selected = run/'D/ema_025.pt'
    assert lock['epoch']==25 and digest(selected)==lock['weight']
    assert read(run/'final_audit.json')['selected_sha256']==lock['weight']
    state = np.load(run/'cache/state.npy',mmap_mode='r')
    starts=np.array([state[e['start']] for e in meta['episodes'] if e['split']=='train'],dtype=float)
    assert starts.shape==(50,7)
    starts[:,:6] = np.rad2deg(starts[:,:6])
    existing_b1 = profiles['B1-native-roi74-six-20261204']
    prior=np.array(existing_b1['start_range'],dtype=float)
    ranges=np.column_stack((np.minimum(starts.min(axis=0),prior[:,0]),np.maximum(starts.max(axis=0),prior[:,1])))
    profile=dict(task='B1',label=existing_b1['label'],family='ODE',version='D25 · 50条 · 相对末端 · 双相机',
                 execution_mode='i1_native_can',group='D',epoch=25,updates=25*321,
                 representation='relative_tool_no_state',end_mode='stop',fps=30,
                 start_range=ranges.tolist(),duration=existing_b1['duration'],
                 dataset='../offline_diagnostics/b1_d_train50_20261209/cache',
                 checkpoint='../offline_diagnostics/b1_d_train50_20261209/D/ema_025.pt',
                 sha256=lock['weight'],metadata_sha256=pre['protocol']['indices']['metadata.json'],
                 model_sha256=pre['protocol']['frozen']['model.py'],
                 manifest=digest(run/'cache/selection.json'),gripper_transport='pika_usb17')
    key='B1-Train50-D25-20261209'
    p.write_text(json.dumps({key:profile,**profiles},ensure_ascii=False,indent=2)+'\n')
    adapter=stage/'i1_policy.py'
    insert='    task, family, group = (profile[key] for key in ("task", "family", "group"))'
    replace_once(adapter,insert,insert+'\n    if task == "B1" and family == "ODE" and group == "D":\n        from b1_d25_policy import load\n        return load(profile, device, WORK)')
    runner=stage/'runner.py'
    replace_once(runner,"if native_i1 and (profile['task'] != 'I1' or profile['family'] != 'ODE'",
                        "if native_i1 and ((profile['task'] != 'I1' and task != 'B1-Train50-D25-20261209') or profile['family'] != 'ODE'")
    print(json.dumps(dict(key=key,profile=profile,start_reference=starts.min(0).tolist(),start_reference_max=starts.max(0).tolist(),prior=prior.tolist()),ensure_ascii=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))

