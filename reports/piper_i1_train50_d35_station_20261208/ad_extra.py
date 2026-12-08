"""Check every trained holdout window and distinguish branch changes from feedback mismatch."""
from ad_replay import *
from i1_eef_ik import fk as IKfk
from eef4eval import _wood, _indexed, _inputs
from bus import LIMITS
def demo(m,ref):
    plans=c.plan('test');allids=_indexed(c,'test',plans)
    mx=[];peaks=[];jumps=[];violations=0;overs=[];per=[]
    limits=np.radians(np.array(LIMITS))
    assert len(limits)==6
    for p,ids in zip(plans,allids):
        sl=slice(p['lo'],p['hi'])
        event=binary_events(c.command[sl,6],c.gripper_valid[sl],c.gap_after[sl],3)['close']
        goal=fk(c.command[p['lo']+int(event),:6])[0]
        endpoints={};counts=[]
        for j in range(0,len(ids),12):
            ix=ids[j:j+12]
            h,q,a=_inputs(c,p,ix)
            y=m.predict_raw(m.model,h,q,a)
            ref_pose=T.predict(ref,'D',h,q,a)
            mx.append(errors('D',y,ref_pose))
            angles=y[:,:,:6]
            violations+=int(np.sum(((angles<limits[:,0])|(angles>limits[:,1])).any(axis=-1)))
            jumps.extend(np.max(abs(np.degrees(np.diff(angles,axis=1))),axis=(1,2)).tolist())
            for i,idx in enumerate(ix):
                endpoints[idx]=angles[i]
                if idx+7>p['lo']+event:continue
                dx=_wood(h[i,-1,1])
                if dx is None or abs(dx)<5:continue
                axis=wrist_left(q[i,:6].astype(float),camera)
                current=fk(q[i,:6])[0]
                remaining=(goal-current)[:2]@axis
                if -np.sign(dx)*remaining<=0:continue
                proj=(ref_pose[0][i]-current)[:,:2]@axis
                excess=float((np.sign(remaining)*proj).max()-abs(remaining))
                counts.append(excess)
        seams=[float(abs(np.degrees(endpoints[i][0]-endpoints[i-8][-1])).max()) for i in ids if i-8 in endpoints]
        peaks+=seams;overs+=counts
        per.append(dict(n=len(counts),cross=sum(x>0 for x in counts),max_mm=max(counts,default=None),seam_max_deg=max(seams)))
    assert len(jumps)==1343 and np.max(mx)<.001
    return dict(windows=len(jumps),slots=len(jumps)*8,outside_nominal_joint_limits=violations,ik_residuals=np.max(mx,0).tolist(),
                max_step_per_block_deg=triple(jumps),seam_deg=triple(peaks),count=len(overs),past_reference=sum(x>0 for x in overs),
                max_excess_mm=max(overs),excess_mm=triple(overs),per=per)
def branch(m,p):
    data=lines(p);rows=[x for x in data if x.get('sent_ids')];s=next(x for x in data if x['event']=='start')
    root=p.with_suffix('');inputs={x['stamp']:x for x in lines(root/'inputs.jsonl')}
    def img(x):
        bgr=cv2.imread(str(root/x['images']['model']))
        return np.stack(np.split(bgr[:,:,::-1],2,axis=1)).transpose(0,3,1,2)
    prev=np.array(s['initial']);last=None;parts=[];drifts=[]
    for i,r in enumerate(rows):
        z=inputs[r['stamp']];q=np.array(r['q']);plan=z['plan']
        if plan['recomputed']:
            h=np.stack([img(u) for u in z['window']])[None].copy()
            local=net.local_actions(m.model,h)[0]
            y=solve(q[:6],local[:,:6])
            if last is not None:
                jump=np.degrees(y[0]-last)
                k=int(np.argmax(abs(jump)))
                parts.append(dict(row=i+1,axis=k+1,change=jump[k],previous_to_measured=np.degrees(q[k]-last[k]),
                                  measured_to_new=np.degrees(y[0,k]-q[k])))
        off=plan['offset'];last=y[off]
        # This alternative only tests the decoder on the recorded servo residuals.
        # The new commands are never transmitted. No model of changed images.
        original_prev=np.array(rows[i-1]['sent'] if i else s['initial'])
        q_new=q.copy();q_new[:6]+=prev[:6]-original_prev[:6]
        measured=np.array(r['measured_at_send']);measured[:6]+=prev[:6]-original_prev[:6]
        if plan['recomputed']:alt=solve(q_new[:6],local[:,:6])
        dt=(r['mono_ns']-(rows[i-1] if i else s)['mono_ns'])*1e-9
        req=alt[off].tolist()+[float(local[off,6])]
        new=bounded_i1_target(req,measured.tolist(),prev.tolist(),dt,b3_tracking=True,arm_only=True)
        drifts.append(float(np.max(np.abs(np.degrees(np.array(new)-prev[:6])))))
        prev=np.array(new+[30. if req[-1]<50 else 70.])
    return dict(worst=max(parts,key=lambda v:abs(v['change'])),rebased_residual_sim_steps=len(drifts),bound_step_deg=triple(drifts))
k,p=next((k,p) for k,p in runner.PROFILES.items() if p['task']=='I1' and p['group']=='D')
m=runner.load_policy(p);ref=T.load_ema(ds,'D',pre,out/'D/ema_035.pt')
res={'holdout':demo(m,ref),'seams':[branch(m,p) for p in [f1,f2]]}
print(json.dumps(res,default=lambda x:x.item(),allow_nan=False))
