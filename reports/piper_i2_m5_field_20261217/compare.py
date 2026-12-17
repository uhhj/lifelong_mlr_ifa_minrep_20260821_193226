from inputs import *
import hashlib,time
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
def stamp(r,start):
    return time.strftime('%H:%M:%S',time.localtime((r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9))
import torch,runner
from i1_native_can import bounded_i1_target
from i2_m5_motion import blend_target
from i2_m5 import Correction
from bus import TargetGuardFault
from scipy.spatial.transform import Rotation
from contextlib import redirect_stdout
from io import StringIO
def angle(r,b):
    return float(np.linalg.norm(Rotation.from_matrix(r.T@b).as_rotvec())*180/np.pi)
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
def audit():
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_num_threads(2)
    with redirect_stdout(StringIO()):net=runner.load_policy(runner.PROFILES[key])
    bank=dict(np.load('bank.npz'))
    hand=fk(state[[m['close'] for m in train],:6].astype(float))[1]
    ref=Rotation.from_matrix(hand).mean().as_matrix()
    out=[]
    for k,f in enumerate(F,1):
        t,q,p,x,c,g,a,h=calc(f)
        st=get(f)[1]
        sent=np.array([v['sent'] for v in a])
        ids=[i for i,v in enumerate(h)if v['plan']['recomputed']]
        net.reset_history()
        ctl=Correction(bank,q[0],rgb(f,h[0]))
        points=[];errors=[];model_errors=[];differ=0;invalid=[];width_impact=[]
        for i,end in zip(ids,ids[1:]+[len(q)]):
            v=h[i]['plan']
            frames=rgb(f,h[i])
            if v['solve_reason']=='window_changed':
                net._discard_plan()
                ctl=Correction(bank,q[i].astype('f').astype(float),frames)
            assert len(net.post.close_history)==v['prior_steps']

            net.rows=np.array(v['state_rows'],np.float32)
            obs=q[i].astype('f')
            old=net._rollout(frames[None],obs,obs)
            adj=ctl.plan(obs.astype(float),old,frames[-1,1],net.info['handle_scores'],net.info['phase_weights'])
            inds=[w['plan']['offset'] for w in h[i:end]]
            for j in inds:
                net.post.close_history.append(bool(net.original[j]))
                ctl.acknowledge(adj[j,6])
            old=old[inds];adj=adj[inds]
            model_errors.append(float(np.max(abs(adj[:,:6]-p[i:end,:6]))))
            base=segment(old,i,end,a,st,'m4',0)
            test=segment(p[i:end],i,end,a,st,'m5',v['m5_weight'])
            errors.append(float(np.max(abs(sent[i:end,:6]-test))))
            differ+=int(np.sum(old[:,6]!=p[i:end,6]))
            if base is None:invalid.append(i)
            if i==0 or (k==4 and i<10) or (k==1 and (i<15 or i<=268<end or i<=145<end)) or (k==3 and i<60):
                res=dict(i=i,t=field(t[i]),n=end-i,blend=field(ctl.urgency),retry=field(ctl.retry))
                res['raw_err_rad']=model_errors[-1]
                for name,z in [('coordinated',segment(p[i:end],i,end,a,st,'m5',1)),('original',old),('adapted',adj),('raw_processed',base),('final',test)]:
                    if z is None:continue
                    zpos,r=fk(z[-1,:6])
                    res[name]=[field(zpos-x[i]),field(angle(r,ref))]
                res['observed']=field(x[min(end,len(x)-1)]-x[i])
                points.append(res)
        assert max(errors)<1e-5 and not differ
        assert max(model_errors)<1e-5,(k,max(model_errors))
        out.append(dict(k=k,n=len(t),blocks=len(ids),max_error=max(errors),max_raw=max(model_errors),grip_diff=differ,unreplayable=invalid,points=points))
    return out
print(json.dumps(audit()))