"""Replay an archived input stream twice. No console, hardware or device backends are started."""
import sys,json
from pathlib import Path
import numpy as np
import torch,cv2
from audit import setup,get,xyz,r,vec
import audit

@torch.inference_mode()
def paired(station):
    setup(station)
    import runner
    from i1_schedule import seq_of,stamp_of
    from i1_native_can import bounded_i1_target
    torch.set_num_threads(2)
    model=runner.load_policy(runner.PROFILES[audit.kr])
    assert model.retry and model.geometry
    out=[]
    for path in audit.xp:
        a,b,c=get(path)
        assert runner.PROFILES[audit.kr]==a[0]['policy']
        imgs={}
        def infer(use):
            model.geometry=use
            model.reset_history()
            p=[]; tags=[]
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
                p.append(model.predict_window(np.stack(pix),query,list(map(stamp_of,pairs)),list(map(seq_of,pairs))))
                s=model.trace
                assert s['ready']
                tags.append([s['policy_stage'],s['jaw_intent'],s['recomputed']])
            return np.array(p),tags
        on,t=infer(True)
        off,t0=infer(False)
        actual=np.array([z['p'] for z in c])
        err=np.max(np.abs(on-actual))
        assert err<1e-4 and t==[[z['plan'][k] for k in ('policy_stage','jaw_intent','recomputed')] for z in c],err
        starts=[i for i,(s,_,u) in enumerate(t) if u]+[len(b)]
        lim_err=0.;blocks=[]
        for i,k in zip(starts,starts[1:]):
            if t[i][0]!='post':continue
            # Same real feedback, dt and last sent anchor at the start of each block.
            # Apply the existing target math recursively only within this prefix.
            def limit(pred):
                nonlocal lim_err
                last=b[i-1]['sent']
                for j in range(i,k):
                    dt=(b[j]['mono_ns']-b[j-1]['mono_ns'])/1e9
                    last=list(bounded_i1_target(pred[j].tolist(),b[j]['measured_at_send'],last,dt,b3_tracking=True,arm_only=True))+[pred[j,6]]
                    if pred is on:
                        lim_err=max(lim_err,float(np.max(np.abs(np.asarray(last[:6])-b[j]['sent'][:6]))))
                return last
            u,v=limit(on),limit(off)
            assert lim_err<1e-4,lim_err
            ref=xyz(b[i-1]['sent'])
            blocks.append(dict(steps=[i+1,k],width=r(b[i]['q'][6]),on=vec(xyz(u)-ref),off=vec(xyz(v)-ref),
                diff=vec(xyz(u)-xyz(v)),raw_diff=vec(xyz(on[k-1])-xyz(off[k-1]))))
        i0=blocks[0]['steps'][0]-1
        out.append(dict(frames=len(b),gpu=bool(model.graph and model.post.graph),raw_err=float(err),sent_err=lim_err,
            pre_max=float(np.max(np.abs(on[:i0]-off[:i0]))),decisions_changed=sum(u!=v for u,v in zip(t,t0)),
            goal_changes=int((on[:,6]!=off[:,6]).sum()),blocks=blocks))
    return out
if __name__=='__main__':print(json.dumps(paired(Path(sys.argv[1]).resolve())))
