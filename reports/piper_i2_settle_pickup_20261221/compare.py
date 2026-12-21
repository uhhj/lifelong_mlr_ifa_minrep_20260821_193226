"""GPU replay with unchanged observations. No GUI or robot connection."""
from audit import *
from functools import lru_cache
import torch,copy
from retain_predictor import Retain
from settle_predictor import SettleHeld
from sustain_predictor import geometry,physical
from catalog import WORK
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.40)
torch.backends.cuda.matmul.allow_tf32=False
catalog=json.loads((s/'profiles.json').read_bytes())
baseline=catalog['I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220']
parent=catalog['I2-MLR-IFA-E15-A23-20261218']
assert WORK==s.parent
assert {k for k in set(baseline)|set(cfg)if cfg.get(k)!=baseline.get(k)}=={'arm_adapter','version','settle_transition','settle_held'}
assert zhash(WORK/parent['checkpoint'])==parent['sha256']
@lru_cache(maxsize=64)
def image(p):
    z=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    assert z.shape==(144,384,3)
    return np.stack(np.hsplit(z,2))
def payload(f,row):
    w=row['window']
    x=np.stack([image(f.d/u['images']['model'])for u in w])
    seq=[tuple(u['cameras'][k]['sequence']for k in ('external','wrist'))for u in w]
    assert len(seq)==8 and np.all(np.diff(seq,axis=0)==1)
    return x,dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute'),row['history'],seq
def cp(e):return torch.load(WORK/e['checkpoint'],weights_only=True,map_location='cpu',mmap=True)
def armheads(model):
    ori,su=cp(parent),cp(baseline)
    assert ori['action_units']==su['action_units'] and ori['decoder'].keys()==su['decoder'].keys()
    assert all(torch.equal(x,su['decoder'][k])for k,x in ori['decoder'].items()if not k.startswith('policy_head.'))
    a=copy.deepcopy(model.core.net.policy_head)
    a.head.load_state_dict({k[12:]:v for k,v in ori['decoder'].items() if k.startswith('policy_head.')},strict=True)
    return a.requires_grad_(False).eval()
def step_stats(f,values,idx,goal):
    target,R=fk(values[idx,:6])
    p=f.xq[idx];d=target-p
    proj=np.linalg.norm(p[:,:2]-goal,axis=1)-np.linalg.norm(target[:,:2]-goal,axis=1)
    return dict(n=len(idx),avg=d.mean(0).round(4),toward=int((proj>0).sum()),mean_xy_gain=round(proj.mean(),4),
       down=int((d[:,2]<0).sum()),minus_x=int((d[:,0]<0).sum()),avg_tilt_delta=round((tilt(R)-tilt(f.Rq[idx])).mean(),4))
def cmp(f,m,head):
    m.reset_history()
    state=[];e15=[];steady=[];ph=[];logit=[]
    vhash=hashlib.sha256()
    for j,row in enumerate(f.rows):
        inputs=payload(f,row)
        vhash.update(inputs[0].tobytes())
        out=m.predict_window(*inputs)
        state.append(out)
        tr=m.trace
        ph.append(tr['m6_stage'])
        logit.append(tr['jaw_logits'])
        q=np.asarray(tr['state_rows'][-1],np.float32)[:6].astype(float)
        for a,b in ((steady,m.approach),(e15,head)):
            a.append(q+np.asarray(b(m.core.latent)[0].tolist()[:6])*m.units)
        if f.i<5 and j>=f.oa+1:assert tr['arm_model']=='sustain' or tr['arm_model']=='settle_held'
    state=np.asarray(state);goals=state[:,6].astype(int)
    change=[[j,goals[j]]for j in [0,*flip(goals)]]
    start=f.oa+1
    ref=f.p
    pos=fk(state[:,:6])[0]
    delta=np.linalg.norm(pos-f.xp,axis=1)
    peak=delta[start:].argmax()+start
    result=dict(i=f.i+1,windows=f.n,source=zhash(f.file),rgb=vhash.hexdigest(),changes=change,
       different_goals=int((goals!=f.cmd).sum()),max_post_difference_mm=float(delta[peak]),worst_frame=peak)
    if f.i<5:
        if type(m) is SettleHeld:result['identical_to_installed']=dict(arm_error_rad=float(abs(state[:,:6]-f.p[:,:6]).max()),
            phase_differences=int((np.array(ph)!=f.stage).sum()),logit_max=float(abs(np.array(logit)-f.scores).max()))
        su=fk(np.array([k['sustain_proposal'] for k in f.pl[start:]]))[0]
        result.update(post_n=len(su),max_vs_pure_sustain_mm=float(np.linalg.norm(su-pos[start:],axis=1).max()),
             same_phases_after_release=int(np.sum(np.array(ph)[start:]==f.stage[start:])),
             max_post_logit_difference=float(np.max(abs(np.array(logit)[start:]-f.scores[start:]))),
             same_goal_after_release=int(np.sum(goals[start:]==f.cmd[start:])),
             first_pre_close_error=float(np.max(abs(state[:f.change[0],:6]-f.p[:f.change[0],:6]))))
    if f.i in (0,2,4,5):
        jj,kk,ll,hh=phases(f)
        _,_,goal=firstgoal(f)
        # The two intervals are aligned on measured height, independently of each model output.
        stop=f.c+1 if f.c else f.n
        window={'before_low':np.arange(hh,ll),'low_first_20':np.arange(ll,min(ll+20,stop))}
        candidates={'recorded':ref,'model':state,'steady':np.asarray(steady),'E15':np.asarray(e15)}
        result['steps']={name:{mname:step_stats(f,v,idx,goal)for mname,v in candidates.items()}for name,idx in window.items()}
        result['frames']=[int(j)for j in (hh,ll)]
        if f.i==5 and type(m) is SettleHeld:
            j=np.arange(hh,ll)
            # Independent XY target from the successful finger closing pose. No tabletop mapping.
            truth=f.xyz[f.c,:2]
            result['actual_close_point']={k:step_stats(f,v,j,truth)for k,v in candidates.items()}
            # Sensitivity to segmentation, outcome defined separately per window, not a rollout.
            for block,ids in [('above40',j[f.xyz[j,2]>40]),('under40',j[f.xyz[j,2]<=40])]:
                if len(ids):result[block]={k:step_stats(f,v,ids,truth)for k,v in candidates.items()}
    return result
@torch.inference_mode()
def compare():
    name=sys.argv[2]
    assert name in ['direct','installed']
    m=Retain(baseline)if name=='direct'else SettleHeld(cfg)
    head=armheads(m)
    results=[]
    with torch.jit.optimized_execution(False):
        for i in map(int,sys.argv[3:]):
            x=cmp(Trial(i).inputs(),m,head)
            results.append(x)
    output(dict(method=name,replay=results,peak_mib=torch.cuda.max_memory_reserved()//1048576))
if __name__=='__main__':compare()
