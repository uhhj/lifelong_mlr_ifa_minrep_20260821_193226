"""In-memory comparison using only recorded eight-frame windows. No input device or actuator."""
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
import json,sys,hashlib
import numpy as np
import cv2,torch
S=Path(sys.argv[1])
sys.path.insert(0,str(S))
import runner
from sustain_predictor import geometry,physical
from retain_predictor import Retain
from i1_eef_ik import fk
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated
from i2_m5_motion import blend_target
WD=S.parent
STAMPS=["20261220_231944","20261220_232051","20261220_232156","20261220_232315"]
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lines(f):return [json.loads(y)for y in f.open('rb') if y.strip()]
@lru_cache(maxsize=192)
def image(p):
    rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    return np.stack(np.hsplit(rgb,2))
def records(st,limit=None):
    p,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
    r=p.with_suffix('');a=[x for x in lines(p)if x.get('sent')]
    h={x['stamp']:x for x in lines(r/'inputs.jsonl') if x.get('mode_at_query')=='execute'}
    for y in a[:limit]:
        row=h[y['stamp']]
        w=row['window']
        pix=np.stack([image(r/z['images']['model'])for z in w])
        seq=[tuple(z['cameras'][k]['sequence']for k in ('external','wrist'))for z in w]
        assert len(w)==8 and np.all(np.diff(seq,axis=0)==1)
        req=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
        yield (pix,req,row['history'],seq),y,row
@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.32)
    ID='I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220'
    cfg=runner.PROFILES[ID]
    assert sha(S/'retain_predictor.py')=='5fdaac9cbafcb005461be4cff90850b4d328a167e78c757c78cacea2b91ad80c'
    m=runner.load_policy(cfg)
    assert type(m)==Retain
    seeds=[next(records(k))for k in STAMPS]
    def switch(i,j,mask):
        a,y,r=seeds[i]
        c=seeds[j][0]
        q=deepcopy(a[1])
        im=a[0].copy()
        if 'W' in mask:im[:,1]=c[0][:,1]
        if 'T' in mask:im[:,0]=c[0][:,0]
        if 'G' in mask:
            for row,x in zip(q['state_rows'],c[1]['state_rows']):row[6]=x[6]
            q['q'][6]=c[1]['q'][6]
        if 'J' in mask:
            for row,x in zip(q['state_rows'],c[1]['state_rows']):row[:6]=x[:6]
            q['q'][:6]=c[1]['q'][:6]
        m.reset_history()
        z=m.predict_window(im,q,a[2],a[3])
        assert z[6]==55 and m.trace['arm_model']=='steady'
        if not mask:assert z==y['p']
        # Apply the output displacement at the original pose to isolate rerouting.
        ref=np.array(a[1]['state_rows'][-1],np.float32)[:6].astype(float)
        delta=np.array(z[:6])-np.array(q['state_rows'][-1],np.float32)[:6].astype(float)
        da=fk(ref[None]+delta)[0][0]-fk(ref[None])[0][0]
        return da.round(5).tolist()
    res=[]
    for i,j in ((0,1),(1,0),(1,2),(1,3),(2,1),(3,1)):
        res.append(dict(origin=i+1,source=j+1,delta_xyz={k:switch(i,j,k)for k in ('','W','T','G','J','WT','JG','WTJG')}))
    print(json.dumps(res,allow_nan=False))
if __name__=='__main__':run()
