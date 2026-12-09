"""Replay all retained test windows through the station predictor without opening devices."""
from decimal import Decimal
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch

stage, station, run, out = map(Path,sys.argv[1:5])
project=run.parent.parent
sys.path[:0]=[str(stage),str(station),str(run/'code')]
from catalog import catalog
import runner
from i1_eef_ik import fk
import b1train as training
import b1eval as evaluation

training.initialize(run.parent/'i1_ode_v3_bc_20261207',run.parent/'i1_train50_ode_eef_abcd_20261208')
key='B1-Train50-D25-20261209'
p=catalog()[key]
live=runner.load_policy(p)
reference=training.load_ema(training.Dataset(run/'cache'),run/'D/ema_025.pt',training.read(run/'preflight.json'))
geometry=training.E.G
data=evaluation.Cache(run/'cache')
episodes=data.episodes('test')
cv2.setNumThreads(1)
rows=[]
for e in episodes:
    ep=e['ep']
    initial=ep['start']; raw_start=ep['source_rows_inclusive'][0]
    root=station.parent/'recordings'/ep['episode_id']
    raw=[json.loads(line) for line in (root/'alignment.jsonl').read_bytes().splitlines()]
    seq=[tuple(r['cameras'][v]['sequence'] for v in ('overhead','wrist')) for r in raw]
    stamps=[r['sample_monotonic_ns'] for r in raw]
    camera=root/'episode0/camera/color'
    names=[f.name for f in sorted((camera/'overhead').glob('*.jpg'),key=lambda p:Decimal(p.stem))]
    assert len(raw)==len(names)
    cached={}
    def from_original(k):
        if k not in cached:
            both=[cv2.imread(str(camera/v/names[k]),cv2.IMREAD_COLOR) for v in ('overhead','wrist')]
            cached[k]=live.prepare_views(both)
        return cached[k]
    maxima=np.zeros(3)
    blocks=0
    previous=None
    live.reset_history()
    mode_comparison=[]
    for j in e['bases']:
        k=raw_start+int(j)-initial
        hist=np.stack([from_original(t) for t in range(k-7,k+1)])
        training_hist=data.history(e,j)
        np.testing.assert_array_equal(hist.transpose(0,1,4,2,3),training_hist)
        ts,cs=stamps[k-7:k+1],seq[k-7:k+1]
        q=np.array(data.state[j],copy=True)
        prev=q if previous is None else previous
        query=dict(mode_at_query='execute',execution=1,q=q.tolist(),
                   previous_sent=prev.tolist(),previous_stamp=None if previous is None else previous_stamp)
        got=np.asarray(live.predict_window(hist,query,ts,cs))
        if live.trace['recomputed']:
            xyz,rotation,width=training.E.predict(reference,'D',training_hist[None],q[None],prev[None])
            ref_pose=(xyz[0],rotation[0],width[0])
            actual=live.chunk
            pos,rot=fk(actual[:,:6])
            err=np.array([np.linalg.norm(pos-ref_pose[0],axis=-1).max(),
                          geometry.rotation_deg(rot,ref_pose[1]).max(),
                          abs(actual[:,6]-ref_pose[2]).max()])
            maxima=np.maximum(maxima,err)
            mode_comparison.extend((actual[:,6]<50)==(ref_pose[2]<50))
            blocks+=1
        else:
            assert np.array_equal(got,live.chunk[live.trace['offset']])
        previous=got
        previous_stamp=ts[-1]
    assert max(maxima)<.001 and all(mode_comparison)
    rows.append(dict(episode_id=ep['episode_id'],group=ep['group'],reverse_rank=ep['reverse_rank'],windows=len(e['bases']),
                     history_frames=8,rollout_blocks=blocks,rollout_steps=blocks*8,
                     max_pos_mm=float(maxima[0]),max_rot_deg=float(maxima[1]),max_width_mm=float(maxima[2]),
                     original_camera_pairs=len(cached),gripper_binary_matches=sum(map(int,mode_comparison))))
    print(ep['reverse_rank'],rows[-1],flush=True)
sim=json.loads((out.parent/'mock.json').read_bytes())
report=dict(profile=key,group='D',sha256=p['sha256'],epoch=p['epoch'],optimizer_steps=p['updates'],device='cuda',
            windows=rows,verified=True,native_can_offline_verified=True,simulated_io=sim,
            reference='B1 D25 training model, preprocessing, tool geometry and train-only normalization',
            scope='Offline station scheduling, EMA prediction parity, inverse kinematics and mocked dispatch')
out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

