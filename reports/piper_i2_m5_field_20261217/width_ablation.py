from inputs import *
import hashlib,time
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
def stamp(r,start):
    return time.strftime('%H:%M:%S',time.localtime((r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9))
import torch,runner
from contextlib import redirect_stdout
from io import StringIO
from i1_native_can import bounded_i1_target
from i2_m5_motion import blend_target
from bus import TargetGuardFault
def segment(group,i,end,a,st,mode,weight):
    prev=a[i-1]['sent'] if i else st['initial']
    before=prev[:6]
    result=[]
    for j in range(i,end):
        dt=(a[j]['mono_ns']-(a[j-1]['mono_ns'] if j else st['mono_ns']))*1e-9
        try:v=bounded_i1_target(group[j-i],a[j]['measured_at_send'],prev,dt,b3_tracking=True,arm_only=True)
        except TargetGuardFault:return None
        if mode=='m5':v=blend_target(group[j-i],prev,v,weight)
        result.append(v)
        prev=v+[float(group[j-i,6])]
    return np.array(result)

@torch.inference_mode()
def check():
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_num_threads(2)
    f=F[3]
    t,q,p,x,c,g,a,h=calc(f)
    with redirect_stdout(StringIO()):net=runner.load_policy(runner.PROFILES[K])
    ids=[i for i,v in enumerate(h) if v['plan']['recomputed']]
    def one(correction):
        net.reset_history()
        blocks=[];scores=[]
        for i,end in zip(ids,ids[1:]+[len(t)]):
            plan=h[i]['plan']
            if plan['solve_reason']=='window_changed':net._discard_plan()
            frames=rgb(f,h[i])
            st=np.asarray(plan['state_rows'],np.float32)
            if correction and i in (77,253):
                ix=np.flatnonzero(st[:,6]<=0)
                assert len(ix)==1
                st[ix,6]=(st[ix-1,6]+st[ix+1,6])*.5
            net.rows=st
            obs=q[i].astype('f')
            pred=net._rollout(frames[None],obs,obs)
            for row in h[i:end]:
                n=row['plan']['offset']
                blocks.append(pred[n]);scores.append(net.info['close_score'][n])
                net.post.close_history.append(bool(net.original[n]))
                net.corrector.acknowledge(pred[n,6])
        return np.array(blocks),np.array(scores)
    raw,s0=one(False)
    fix,s1=one(True)
    assert np.max(abs(raw-p))<1e-5
    st=get(f)[1]
    ab=[]
    for i in (77,253):
        end=ids[ids.index(i)+1]
        w=h[i]['plan']['m5_weight']
        processed=[segment(z[i:end],i,end,a,st,'m5',w) for z in [raw,fix]]
        if any(x is None for x in processed):ab.append(None)
        else:ab.append(field(np.max(np.linalg.norm(fk(processed[1])[0]-fk(processed[0])[0],axis=1))))
    return dict(processed_mm=ab,max_rad=float(np.max(abs(raw-p))),jaw_changes=np.flatnonzero(fix[:,6]!=raw[:,6]).tolist(),
        score_change=float(max(abs(s1-s0))),tip_delta_mm=field([np.max(np.linalg.norm(fk(fix[i:j,:6])[0]-fk(raw[i:j,:6])[0],axis=1)) for i,j in [(77,85),(253,261),(261,477),(477,len(q))]]))
print(json.dumps(check()))