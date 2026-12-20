"""Reconstruct immutable inputs independently of training and checkpoint choice."""
from common_stage import *
from functools import lru_cache
import cv2
import runner
from sustain_predictor import Sustain
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated
from i2_m5_motion import blend_target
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

def project(req,measured,previous,dt,obs):
    limited=bounded_i1_target(req,measured,previous,dt,b3_tracking=True,arm_only=True)
    return coordinated(previous,blend_target(req,previous,limited,0.),obs,req,0.)
def snapshot():
    cfg=runner.PROFILES['I2-MLR-IFA-E15-Sustain1560-A23-20261220']
    assert cfg['sha256']==sha(SUSTAIN) and cfg['jaw_step']['sha256']==sha(A23)
    assert cfg['gripper_transport']=='pika_usb17' and [cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm'],cfg['duration']]==[5,30,55,30]
    m=runner.load_policy(cfg)
    assert isinstance(m,Sustain)
    head=copy.deepcopy(m.core.net.policy_head)
    head.head.load_state_dict({k[12:]:v for k,v in load(STEADY)['decoder'].items()if k.startswith('policy_head.')},strict=True)
    return m,head.requires_grad_(False).eval()
@torch.inference_mode()
def run():
    cv2.setNumThreads(1);seed()
    audit();m,steady=snapshot()
    metrics=[]
    for i,(st,h,h1,n) in enumerate(read(D/'lock.json')['records']):
        p,=(WD/'policy_runs').glob(st+'_*I2-*.jsonl')
        assert sha(p)==h and sha(p.with_suffix('')/'inputs.jsonl')==h1
        start=next(r for r in lines(p)if r['event']=='start')
        t0=start['mono_ns'];last=start['initial']
        data={};errs=[];base=[];checks=[];agree=[]
        m.reset_history()
        for args,y,row in records(st):
            pred=m.predict_window(*args)
            assert m.trace['ready'] and not m.trace['missing_state_indices']
            q=np.asarray(m.trace['state_rows'][-1],np.float32)[:6].astype(float)
            u=steady(m.core.latent)[0].tolist()
            starg=q+np.asarray(u[:6])*m.units
            obs=y['q'];ms=y['measured_at_send']
            dt=(y['mono_ns']-t0)*1.e-9
            old=starg.tolist()+[float(pred[6])]
            req=pred if i<2 else old
            if i!=7:
                errs.append(np.max(abs(np.array(req)-y['p'])))
                agree.append(int(pred[6]==row['plan']['jaw_goal_mm']))
                checks.append(np.max(abs(np.array(m.trace['jaw_logits'])-row['plan']['jaw_logits'])))
                base.append(np.max(abs(np.array(project(req,ms,last,dt,obs))-y['sent'][:6])))
            x,f,t,s=m.first._input()
            for k,v in dict(x=x,stage=f,t=t,visual=m.core.visual,
                 prior_output=s,logit=m.trace['jaw_logits'],cls=m.trace['m6_stage'],
                 steady=starg,sustain=pred[:6],a23=pred[6],h=args[2],
                 q=obs,stamp=y['stamp'],send_ns=y['mono_ns'],meas=ms,previous=last,
                 recorded=y['sent'],dt=dt).items():
                z=v[0].cpu().clone()if isinstance(v,torch.Tensor)else torch.as_tensor(v,dtype=torch.float64 if k not in ('stamp','send_ns','h','cls')else torch.int64)
                data.setdefault(k,[]).append(z)
            t0=y['mono_ns'];last=y['sent']
        db={k:torch.stack(v)for k,v in data.items()}
        assert len(db['q'])==n and db['h'].shape==(n,8)
        errors=[max(a,default=None)for a in (errs,checks,base)]
        print(st,n,errors,sum(agree),flush=True)
        if i!=7:assert max(errors)<1.e-8 and sum(agree)==n
        meta=dict(window=st,n=n,log=h,inputs=h1,max_error=errors,goal_matches=sum(agree)if agree else None)
        meta['cache']=pack('archive_%d.pt'%i,db)
        metrics.append(meta)
        save('archive_private.json',metrics)
    assert sum(r['n']for r in metrics)==2161
    audit()
    print('PASS',torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':run()
