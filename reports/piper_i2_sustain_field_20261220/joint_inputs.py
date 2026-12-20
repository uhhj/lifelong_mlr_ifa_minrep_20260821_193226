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
from sustain_predictor import Sustain,physical
from i1_eef_ik import fk
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated
from i2_m5_motion import blend_target
WD=S.parent
STAMPS=["20261220_211928","20261220_212020","20261220_150317","20261220_150417","20261220_150631","20261220_150738","20261220_150902","20261217_205040"]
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
from ready_predictor import I2Ready
@torch.inference_mode()
def probe():
    cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.4)
    cfg=runner.PROFILES['I2-MLR-IFA-E15-Sustain1560-A23-20261220']
    assert cfg['jaw_step']['sha256']=='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
    # Reuse the original jaw path and its memory. No arm commands are constructed.
    m=I2Ready(cfg)
    n=107
    logged=list(records(STAMPS[0],n))
    def positions(a):
        return fk(np.array([x[1]['q'][:6]for x in a]))[0][:,1]
    y=positions(logged)
    # Keep the actual first 90 decisions, session time and scene origin fixed in every test.
    m.reset_history()
    for args,row,window in logged[:90]:
        p=m.predict_window(*args)
        assert p[6]==row['p'][6] and np.array_equal(m.trace['jaw_logits'],window['plan']['jaw_logits'])
    memory=m.memory.clone()
    labels=[]
    for k,l in ((2,120),(7,126)):
        archive=list(records(STAMPS[k],l))
        dist=np.abs(y[:,None]-positions(archive)[None])
        # Each substitute is an intact eight-image stream. Match nominal depth independently.
        idx=np.argmin(dist,1)
        variants=[]
        for key in ['none','123456','7','123','456','246','135']:
            m.memory.copy_(memory)
            m.core.clear_frames()
            change=[];logits=[]
            for j,(original,a,r) in enumerate(logged[90:],90):
                alt=archive[idx[j]][0]
                pixels=original[0].copy()
                if 'E' in key:pixels[:,0]=alt[0][:,0]
                if 'W' in key:pixels[:,1]=alt[0][:,1]
                state=dict(original[1])
                for field in ['state_rows','q']:
                    value=np.array(state[field],float)
                    if key!='none':
                        idxs=[int(d)-1 for d in key]
                        value[...,idxs]=np.array(alt[1][field],float)[...,idxs]
                    state[field]=value.tolist()
                p=m.predict_window(pixels,state,*original[2:])
                assert not m.trace['missing_state_indices']
                if key=='none':
                    assert p[6]==a['p'][6] and np.array_equal(m.trace['jaw_logits'],r['plan']['jaw_logits'])
                z=m.trace['jaw_logits']
                logits.append([round(x,5)for x in z])
                if not change or change[-1][1]!=p[6]:change.append([j,int(p[6])])
            variants.append(dict(key=key,changes=change,last=logits[-1],close_minus_hold=round(logits[-1][0]-logits[-1][1],4)))
        labels.append(dict(reference=STAMPS[k],windows=n-90,last_index=int(idx[-1]),depth_error_mm=np.percentile(dist[90:].min(1),[50,95,100]).round(3).tolist(),cases=variants))
    print(json.dumps(labels,allow_nan=False))
if __name__=='__main__':probe()
