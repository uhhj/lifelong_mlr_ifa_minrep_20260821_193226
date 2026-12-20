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
    def sustain(q):
        m.graph.replay()
        h=m.core.obs.cpu().numpy().astype(float)
        x=geometry(h,m.sensor['constants'],(12.7,3.76,1.02,10.))
        z=m.embedding.cpu()
        a=z+torch.as_tensor(x@m.matrix[:x.shape[1]],dtype=z.dtype)
        b=m.core.net.policy_head(a.cuda())[0].tolist()
        return q+physical(q,np.asarray(b[:6])*m.units,m.meta)
    results=[]
    with torch.jit.optimized_execution(False):
        for st in STAMPS:
            p,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
            start=next(v for v in lines(p)if v['event']=='start')
            t0=start['mono_ns'];last=start['initial']
            m.reset_history()
            state=m.first.memory.clone()
            arr=[]
            for j,(args,y,r)in enumerate(records(st)):
                prior=m.first.memory.clone()
                current=m.predict_window(*args)
                tr=m.trace
                assert tr['ready']and not tr['missing_state_indices'] and r['plan']['arm_model']==tr['arm_model']
                assert np.array_equal(current,y['p'])and np.array_equal(tr['jaw_logits'],r['plan']['jaw_logits'])
                assert y['sent'][6]==current[-1]
                x,f,t,_=m.first._input()
                state,route,raw=m.first.net.parent(x,f,t,state)
                before,_,unmodified=m.first.net.parent(x,f,t,prior)
                goal=(5,30,55)[int(state[0,0])]
                q=np.asarray(tr['state_rows'][-1],np.float32)[:6].astype(float)
                orig=m.approach(m.core.latent)[0].tolist()
                steady=q+np.asarray(orig[:6])*m.units
                sus=sustain(q)
                assert np.array_equal(sus if m.transferred else steady,current[:6])
                def project(u):
                    req=u.tolist()+[float(current[6])]
                    limited=bounded_i1_target(req,y['measured_at_send'],last,(y['mono_ns']-t0)*1e-9,b3_tracking=True,arm_only=True)
                    return coordinated(last,blend_target(req,last,limited,0.),y['q'],req,0.)
                steadycmd=project(steady);suscmd=project(sus)
                assert np.allclose(suscmd if m.transferred else steadycmd,y['sent'][:6],rtol=0,atol=1.e-10)
                t0=y['mono_ns'];last=y['sent']
                yy=dict(plain=goal,prior=raw[0].tolist(),without_delta=unmodified[0].tolist(),phase=int(route[0]),
                        steady=steady.tolist(),sustain=sus.tolist(),stcmd=steadycmd,sucmd=suscmd)
                if m.transferred and y['q'][6]<6 and (j%5==0 or j<175):
                    old=m.core.obs[:,:,6].clone()
                    altered={}
                    for gap in (5,9.5,11.75,14):
                        m.core.obs[:,:,6].fill_(gap*.001)
                        altered[str(gap)]=sustain(q).tolist()
                    m.core.obs[:,:,6].copy_(old)
                    yy['aperture']=altered
                arr.append(yy)
            results.append(arr)
    print(json.dumps(dict(rows=results,verified=sum(map(len,results)),memory_mib=torch.cuda.max_memory_reserved()//2**20),
                     allow_nan=False,separators=(',',':')))
if __name__=='__main__':run()
