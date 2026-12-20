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
STAMPS=["20261220_231944","20261220_232051","20261220_232156","20261220_232315","20261220_211928","20261220_212020","20261220_150317","20261220_150417","20261220_150631","20261220_150738","20261220_150902","20261217_205040"]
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
    sizes=[]
    def test(q,feedback):
        obs=m.core.obs
        gap=obs[:,:,6].clone()
        v=obs.cpu().numpy().astype(float)
        results={}
        def latent(key):
            if key!='real':obs[:,:,6].fill_(key*.001)
            else:obs[:,:,6].copy_(gap)
            m.graph.replay()
            return m.embedding.cpu().clone()
        def geom(key):
            h=v.copy()
            if key!='real':h[:,:,6]=float(np.float32(key*.001))
            mat=geometry(h,m.sensor['constants'],(12.7,3.76,1.02,10.))
            return torch.as_tensor(mat@m.matrix[:mat.shape[1]],dtype=torch.float32)
        def pred(a,b):
            raw=m.core.net.policy_head((a+b).cuda())[0].tolist()
            return q+physical(q,np.asarray(raw[:6])*m.units,m.meta)
        z=latent('real');g=geom('real')
        low=latent(feedback);geo=geom(feedback)
        obs[:,:,6].copy_(gap)
        return [pred(i,j) for i,j in ((z,g),(low,g),(z,geo),(low,geo))]
    rows=[]
    for i,stamp in enumerate(STAMPS):
        if i in [4,5]:continue
        p,=(WD/'policy_runs').glob(stamp+'_*I2-*.jsonl')
        n=sum(1 for x in lines(p)if x.get('sent'))
        m.reset_history();results=[]
        for j,(args,y,r) in enumerate(records(stamp,211 if i==11 else None)):
            w=y['q'][6]
            loaded=7<w<16 and y['gripper_at_image']['current_ma']<-800 and y['sent'][6]==5
            stalled=i<4 and w<6 and j>=n-45 and (j%5==0 or j<175)
            if not (loaded or stalled):continue
            m.core.predict_window(*args)
            q=np.asarray(m.core.trace['state_rows'][-1],np.float32)[:6].astype(float)
            allq=test(q,11.75 if stalled else 5.)
            if i<4:assert np.max(abs(allq[0]-y['p'][:6]))<1.e-9
            xyz=fk(np.asarray(allq))[0]-fk(np.asarray(y['q'][:6])[None])[0]
            results.append(dict(j=j,test='stalled' if stalled else 'loaded',d=xyz.round(6).tolist()))
        rows.append(dict(i=i,probes=results))
    print(json.dumps(dict(gap=m.sensor['constants']['low'],scale=m.meta['scale'],sensor=m.meta['coordinate'],out=rows),allow_nan=False))
if __name__=='__main__':run()
