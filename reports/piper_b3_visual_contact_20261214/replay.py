"""Read-only B3 E03-R archive analysis. Only completed field runs in this time range."""
import os,sys,json,hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import numpy as np

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    o={r["stamp"]:r for r in rows(f.with_suffix('')/'inputs.jsonl') if r["mode_at_query"]=='execute'}
    return a,b,[o[r['stamp']] for r in b]
def wall(e,r):
    return datetime.fromtimestamp((e['wall_ns']+r['mono_ns']-e['mono_ns'])/1e9,timezone(timedelta(hours=8))).strftime('%H:%M:%S')

import cv2
cv2.setNumThreads(1)
def vec(x):return np.round(x,3).tolist()
def r(x):return round(float(x),3)
def setup(station):
    global kr,xp,control,fk,mat
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    logs=station.parent/'policy_runs'
    train=station.parents[1]/'offline_diagnostics/b3_drawer_staged_20261213'
    x,y=read(train/'index.json')['data']['axis']
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    kr='B3-Drawer-J35-OBS55-E03-Retry15-20261214'
    k15='B3-Drawer-J35-OBS55-P0-E03-15-20261214'
    control,=logs.glob('20261214_151930_*_'+k15+'.jsonl')
    xp=[next(logs.glob('20261214_'+d+'_*_'+kr+'.jsonl')) for d in ['171627','171717','171831']]
def xyz(q):return fk(np.asarray(q,dtype=float)[...,:6])[0]@mat

from build import stage_path,KEY,ROOT,save
import torch,time
@torch.inference_mode()
def run(station):
    stage=stage_path(station)
    setup(stage)
    import runner
    from i1_schedule import seq_of,stamp_of
    from i1_native_can import bounded_i1_target
    torch.set_num_threads(2)
    p=runner.PROFILES[KEY]
    assert runner.uses_i1_pika_usb17(p)
    model=runner.load_policy(p)
    assert model.retry and not model.geometry
    assert model.graph and model.post.graph
    assert model.targets.tolist()==model.post.targets.tolist()==[55,15,15,55]
    enabled=model.wrist_fit
    result=[]
    logs=station.parent/'policy_runs'
    extra=[next(logs.glob('20261214_'+n+'_*_B3-Drawer-J35-OBS55-P0-E03-15-20261214.jsonl')) for n in ('151624','151756','152027')]
    for path in xp+[control]+extra:
        a,b,c=get(path)
        imgs={}
        def infer(visual,geo):
            model.geometry=geo
            model.wrist_fit=enabled if visual else None
            model.reset_history()
            p=[];tags=[];retry=[];times=[]
            for i,z in enumerate(c):
                pix=[]; pairs=[]
                for frame in z['window']:
                    name=frame['images']['model']
                    if name not in imgs:
                        rgb=cv2.imread(str(path.with_suffix('')/name))[:,:,::-1]
                        imgs[name]=np.stack(np.split(rgb,2,axis=1))
                    pix.append(imgs[name])
                    pairs.append(tuple(frame['cameras'][n] for n in ['external','wrist']))
                assert len(pairs)==8
                t=z['plan']
                query=dict(q=z['q'],mode_at_query='execute',execution=1,previous_sent=b[i-1]['sent'] if i else z['q'],
                    previous_stamp=b[i-1]['stamp'] if i else None,state_rows=t['state_rows'])
                if t.get('real_window_recovery'):query['real_window_recovery']=t['real_window_recovery']
                start=time.perf_counter_ns()
                p.append(model.predict_window(np.stack(pix),query,list(map(stamp_of,pairs)),list(map(seq_of,pairs))))
                ms=(time.perf_counter_ns()-start)*1e-6
                s=model.trace
                if s['recomputed']:times.append(ms)
                if s['grasp'].get('retry'):retry.append(i+1)
                assert s['ready']
                tags.append([s['policy_stage'],s['jaw_intent'],s['recomputed']])
            return np.array(p),tags,retry,vec(np.percentile(times,[50,95]))
        new,t,retry,ms=infer(True,False)
        orig,t0,rr,_=infer(False,False)
        assert t==t0 and retry==rr
        post=np.array([v[0]=='post' for v in t])
        assert np.array_equal(new[:,6],orig[:,6])
        assert np.array_equal(new[post],orig[post])
        if path in xp:
            baseline,tb,rb,_=infer(False,True)
            actual=np.array([z['p'] for z in c])
            assert np.max(abs(actual-baseline))<1.e-5 and tb==t and rb==retry
            assert np.array_equal(actual[:,6],new[:,6])
        starts=[i for i,(s,_,u) in enumerate(t) if u]+[len(b)]
        close=next(j for j,z in enumerate(new) if z[6]==15)
        def step(pred,j,last):
            dt=(b[j]['mono_ns']-b[j-1]['mono_ns'])*1e-9
            return list(bounded_i1_target(pred[j].tolist(),b[j]['measured_at_send'],last,dt,b3_tracking=True,arm_only=True))+[pred[j,6]]
        def per_block(pred,i,k):
            last=b[i-1]['sent']
            for j in range(i,k):last=step(pred,j,last)
            return xyz(last)-xyz(b[i-1]['sent'])
        blocks=[]
        for i,k in zip(starts,starts[1:]):
            if not i or (k<close-12 and not post[i]):continue
            ref=xyz(b[i-1]['sent'])
            u=per_block(new,i,k)
            v=per_block(orig,i,k)
            blocks.append(dict(steps=[i+1,k],stage=t[i][0],actual=vec(xyz(b[k-1]['sent'])-ref),
                new=vec(u),original=vec(v)))
        def chained(pred):
            # Counterfactual recursion is conditional on recorded observations.
            last=b[0]['sent']
            for j in range(1,len(b)):
                try:last=step(pred,j,last)
                except Exception as e:return [j+1,type(e).__name__,str(e)[:100]]
            return None
        amps=np.linalg.norm(xyz(new[~post])-xyz(orig[~post]),axis=1)
        result.append(dict(start=wall(a[0],b[0]),n=len(b),log=digest(path),inputs=digest(path.with_suffix('')/'inputs.jsonl'),
            retry=retry,first_close=close+1,post=int(post.sum()),post_max=float(np.max(abs(new[post]-orig[post]))),
            goals=[[i+1,int(x[6])]for i,x in enumerate(new) if not i or x[6]!=new[i-1,6]],
            wrist_amplitude_mm=vec(np.percentile(amps,[50,95,100])),at_close_mm=vec(xyz(new[close])-xyz(orig[close])),
            recursive_error=chained(new),original_error=chained(orig),ms=ms,blocks=blocks))
        print(result[-1]['start'],len(b),retry,result[-1]['recursive_error'],ms,flush=True)
        save(ROOT/'replay.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
