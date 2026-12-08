"""Read archived histories through the actual station predictor. No device access."""
from pathlib import Path
import numpy as np,cv2,torch,json,sys,time,hashlib
here,station,run,subset,out,f1,f2=map(Path,sys.argv[1:8])
sys.path[:0]=[str(here),str(out/'code'),str(run/'code'),str(subset)]
import eef4train as T
T.boot(run,subset)
import runner
from i1_native_can import bounded_i1_target
import i1_train50 as net
from i1_eef_ik import solve
from eef4geo import fk,rotation_deg
from evaluate_v3 import wrist_left,Cache,binary_events
from eef4eval import _indexed,_inputs
from over_d35 import estimate
cv2.setNumThreads(1)
read=T.read
pre=read(out/'preflight.json')
ds=T.S.load(run,subset)
c=Cache(run/'cache')
camera=read(station/'wrist_camera.json')
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def triple(v):
    return [round(float(k),6) for k in np.percentile(v,[50,95,100])] if len(v) else []
def errors(g,got,ref):
    xyz,R=fk(got[...,:6])
    return [np.linalg.norm(xyz-ref[0],axis=-1).max(),rotation_deg(R,ref[1]).max(),np.abs(got[...,6]-ref[2]).max()]
def history_check(m,g,ref):
    reports=[]; plans=c.plan('test');ids=_indexed(c,'test',plans)
    for ep,bases in zip(plans,ids):
        lo=ep['lo'];j=ep['row'];start=c.startup[j];r=start['start_source_row']
        rows=lines(station.parent/'recordings'/ep['id']/'alignment.jsonl')[r-7:r+40]
        tags=[x['sample_monotonic_ns'] for x in rows]
        seq=[tuple(x['cameras'][k]['sequence'] for k in ('overhead','wrist')) for x in rows]
        assert tags[7:]==c.stamps_ns[lo:lo+40].tolist()
        im=np.concatenate([c.prefix[j],c.images[lo:lo+40]])
        frames=np.ascontiguousarray(im.transpose(0,1,3,4,2))
        got=[];expect=[];m.reset_history()
        for k in range(40):
            q=c.state[lo+k];a=np.asarray(got[-1] if k else q,dtype=np.float32)
            query=dict(mode_at_query='execute',execution=1,q=q.tolist(),previous_sent=a.tolist(),previous_stamp=tags[k+6] if k else None)
            if k%8==0:
                refpose=T.predict(ref,g,im[k:k+8][None],q[None],a[None])
                expect.append([x[0] for x in refpose])
            got.append(m.predict_window(frames[k:k+8],query,tags[k:k+8],seq[k:k+8]))
            assert m.trace['offset']==k%8 and m.trace['recomputed']==(k%8==0)
        err=errors(g,np.array(got),[np.concatenate(x) for x in zip(*expect)])
        assert err[0]<.001 and err[1]<.001 and err[2]<.001,err
        reports.append(dict(episode_id=ep['id'],history_frames=8,rollout_steps=40,max_pos_mm=err[0],max_rot_deg=err[1],max_width_mm=err[2]))
    return reports
def schedule(m,g,p,fit,quality,ref):
    rows=lines(p);s=next(x for x in rows if x['event']=='start');a=[x for x in rows if x.get('sent_ids')]
    root=p.with_suffix('');inp={v['stamp']:v for v in lines(root/'inputs.jsonl')}
    def img(h):
        frame=cv2.imread(str(root/h['images']['model']))
        return np.stack(np.split(frame[:,:,::-1],2,axis=1)).copy()
    m.reset_history()
    prev=s['initial']; fault=None
    checked=[];sent=[];raw=[];times=[];dts=[];iks=[];ikms=[];hits=[];est=[];errors_all=[]
    for i,x in enumerate(a):
        z=inp[x['stamp']];w=z['window'];stamp=x['stamp']
        assert w[-1]['stamp']==stamp and len(w)==8
        t=(stamp-a[0]['stamp'])*1e-9
        seq=[tuple(y['cameras'][k]['sequence'] for k in ('external','wrist')) for y in w]
        q=np.array(x['q']); pixels=np.stack(list(map(img,w)));stamps=[y['stamp'] for y in w]
        query=dict(mode_at_query='execute',execution=1,q=q.tolist(),previous_sent=prev,
            previous_stamp=a[i-1]['stamp'] if i else None)
        tick=time.perf_counter()
        pred=m.predict_window(pixels,query,stamps,seq)
        elapsed=(time.perf_counter()-tick)*1000
        assert m.trace['offset']==z['plan']['offset'] and m.trace['recomputed']==z['plan']['recomputed']
        if m.trace['recomputed']:dts.append(elapsed)
        raw.append(pred);times.append(t)
        h=np.ascontiguousarray(pixels.transpose(0,1,4,2,3)[None])
        qb=np.array(q[None],dtype=np.float32);pb=np.array(prev,dtype=np.float32)[None]
        if g=='D':
            local=net.local_actions(m.model,h)[0]
            tick=time.perf_counter()
            angles=solve(qb[0,:6],local[:,:6])
            ikms.append((time.perf_counter()-tick)*1000)
            block=np.c_[angles,local[:,6]]
        else:block=m.predict_raw(m.model,h,qb,pb)[0]
        independent=T.predict(ref,g,h,qb,pb)
        errors_all.append(errors(g,block,independent))
        if m.trace['recomputed']:np.testing.assert_allclose(block,m.chunk,atol=1e-6,rtol=1e-6)
        iks.append(np.abs(np.degrees(np.diff(np.vstack((q[:6],block[:,:6])),axis=0))))
        axis=wrist_left(q[:6],camera);x0=fk(q[:6])[0]
        move=(fk(block[:,:6])[0]-x0)[:,:2]@axis
        est0=fit(h[0,-1,1],q)
        # Record a camera-plane ruler as a second, deliberately approximate reference.
        if est0 is not None:
            gray=cv2.cvtColor(np.ascontiguousarray(pixels[-1,1]),cv2.COLOR_RGB2GRAY)
            l=np.flatnonzero(gray[115,:100]<38);r=np.flatnonzero(gray[115,110:]<38)
            ruler=-est0['dx']*q[6]/(r[0]+110-l[-1]) if len(l) and len(r) else None
            est.append(dict(i=i,t=t,**est0,ruler=ruler,end=move[-1],peak=move.max(),recompute=m.trace['recomputed']))
        hits.append(float(block[:,6].min()))
        if fault is None:
            dt=(x['mono_ns']-(s if not i else a[i-1])['mono_ns'])*1e-9
            try:
                prev=bounded_i1_target(pred,x['measured_at_send'],prev,dt,b3_tracking=True,arm_only=True)+[30. if pred[6]<50 else 70.]
                sent.append(prev)
                if est and est[-1]['i']==i:est[-1]['sent_left']=float((fk(np.array(prev[:6]))[0]-x0)[:2]@axis)
            except ValueError as ex:
                fault=dict(query=i+1,elapsed_s=t,reason=str(ex)[:155])
                if g=='A':prev=None
        if prev is None:break
    raw=np.asarray(raw);sent=np.asarray(sent);start=s['initial']
    err=np.max(errors_all,0)
    assert np.all(err<.001),err
    step=lambda ar:np.max(abs(np.degrees(np.diff(np.vstack([start,ar])[:,:6],axis=0))),axis=1)
    return dict(n=len(a),query_count=len(raw),acked_sim=len(sent),fault=fault,recomputed=len(dts),latency_ms=triple(dts),ik_ms=triple(ikms),
       max_pose_error_mm_deg_jaw=err.tolist(),within_chunk_deg=triple(np.max(np.stack(iks)[:,1:],axis=2).ravel()),
       first_from_feedback_deg=triple(np.max(np.stack(iks)[:,0],axis=1)),scheduled_deg=triple(step(raw)),sent_deg=triple(step(sent)) if len(sent) else [],
       min_scheduled_width_mm=float(min(raw[:,6])),min_resolved_width_mm=min(hits),events=est)
def main():
    fit,quality=estimate(run,subset,station)
    result={'quality':quality,'reports':{}}
    for key,p in runner.PROFILES.items():
        if p['task']!='I1' or p['group'] not in ['A','D']:continue
        g=p['group'];m=runner.load_policy(p)
        ref=T.load_ema(ds,g,pre,out/g/('ema_%03d.pt'%p['epoch']))
        windows=history_check(m,g,ref)
        field=[schedule(m,g,path,fit,quality,ref) for path in [f1,f2]]
        result['reports'][key]=dict(profile=key,group=g,sha256=p['sha256'],epoch=p['epoch'],optimizer_steps=p['updates'],
            windows=windows,field=field,device=str(next(m.model.parameters()).device))
        del m,ref
    assert len(result['reports'])==2
    print(json.dumps(result,default=lambda v:v.item(),allow_nan=False))
if __name__=='__main__':main()
