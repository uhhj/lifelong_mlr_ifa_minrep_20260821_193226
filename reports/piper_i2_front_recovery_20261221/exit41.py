"""Calibrate the original handoff intent with measured motion and the observed drawer opening.
Supervision uses only the successful training split. The frozen Move3 exit remains separate.
"""
from front41 import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
def source(sp):
    f=HAND/('samples_'+sp+'.npz')
    assert sha(f)==read(f.with_suffix('.json'))['digest']
    a=dict(np.load(f,allow_pickle=False))
    c=data('demo_'+sp)
    assert np.array_equal(a['idx'],c['j'])
    v=data('visual_'+sp)['pt']
    h=a['features']
    a['input']=phase(a['progress'],h[:,1],h[:,4:15:3],h[:,[15,19,22]],v)
    return a
def provision(sp,seed):
    a=source(sp);rng=np.random.default_rng(seed)
    s=a['input'];p=a['progress'];r=a['rel'];end=a['proxy'][:,4]
    mask=(a['close']>1)&a['mask']&(r<6)
    # Late but incomplete pulls include a slowed-down part of the same demonstration.
    real=np.where(mask)[0]
    low=np.where(mask&(end-p>19)&(p>5))[0]
    high=np.where(mask&(r>=-3)&(r<=3)&(end-p<4))[0]
    records=[]
    def add(ids,x,y,b,k):
        n=len(x)
        assert np.all(mask[ids])
        records.append((x.copy(),np.broadcast_to(y,n).astype('int64'),np.broadcast_to(b,n).astype('f'),ids.copy(),np.full(n,k)))
    add(real,s[real],(r[real]>=-2).astype(int),np.where(r[real]>=-8,2.6,.4),0)
    # Delay changes gripper width and speed independently. Perturb the projected travel and RGB contrast.
    for kind in [1,2,3,4]:
        ix=rng.choice(high if kind<=2 else low,3400);x=s[ix].copy();n=len(x)
        ratio=rng.uniform(.01,.85,(n,1));x[:,2:6]*=ratio
        x[:,6:9]=rng.normal(size=(n,3))*[.58,.17,.18]
        x[:,9:]+=rng.normal(size=x[:,9:].shape)*.12
        if kind==1:
            # Completed pull with smaller apparent travel under different kinematic offsets.
            d=rng.uniform(-27,10,n)
            x[:,0]+=d/34
            x[:,1]+=(-d+rng.normal(size=n)*6)/27.
        if kind==2:
            x[:,0]+=rng.normal(size=n)*.18
            x[:,1]+=rng.normal(size=n)*.15
        if kind==3:
            x[:,0]+=rng.normal(size=n)*.2
            x[:,1]+=rng.normal(size=n)*.15
        if kind==4:
            # Apparent arm travel without exposing the interior is a negative example.
            early=rng.choice(real[p[real]<28],n)
            x[:,9:]=s[early,9:]
            fake=rng.choice(high,n);x[:,:2]=s[fake,:2]
            x[:,6:9]=rng.normal(size=(n,3))*[.85,.6,.35]
        add(ix,x,int(kind<=2),1.,kind)
    g,h,w,idx,group=[np.concatenate(v)for v in zip(*records)]
    return torch.tensor(g),torch.tensor(h),torch.tensor(w),idx,group,a
def fit(seed,weight):
    torch.manual_seed(seed)
    x,y,w,_,_,_=provision('train',4812)
    xx,yy,ww,idx,group,v=provision('val',4823)
    model=nn.Sequential(nn.Linear(x.shape[1],40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,2))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1350,eta_min=.00011)
    board=[]
    for step in range(1,1351):
        ix=torch.randint(len(x),(320,))
        f=x[ix];logit=model(f+torch.randn_like(f)*.04)
        loss=(F.cross_entropy(logit,y[ix],reduction='none')*w[ix]*torch.where(y[ix]==1,1.,weight)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        if step==1:
            assert torch.isfinite(loss);emit('smoke',seed,float(loss.detach()))
        if step%225:continue
        with torch.no_grad():
            m=model(xx).argmax(1).numpy()
            bad=float(m[group==4].mean());ok=float(m[group==1].mean())
            early=float(m[group==3].mean());events=[]
            ix0=idx[group==0]
            gate=m[group==0]
            for i in range(8):
                ids=ix0[(v['ep'][ix0]==i)&(gate==1)]
                if not len(ids):events.append([99,99]);continue
                k=ids[0];events.append([int(v['rel'][k]),float(v['proxy'][k,4]-v['progress'][k])])
            a,b=np.array(events).T
            score=abs(a+2).mean()+np.maximum(b-10,0).sum()*.7+(1.-ok)*8.+bad*12.+early*6.
            name='exit'+str(seed)+'_'+str(step)
            info=dict(key=name,step=step,weight=weight,score=score,events=events,false_empty=bad,short_recall=ok,premature=early)
            board.append(info)
            torch.jit.trace(model.eval(),xx[:3]).save(str(D/(name+'.pt')))
            emit(name,round(score,3),a.astype(int),round(ok,3),round(early,3))
    return board
if __name__=='__main__':
    rank=[]
    for seed,weight in [(412,1.),(413,2.),(414,4.)]:
        rank.extend(fit(seed,weight))
    rank.sort(key=lambda b:b['score'])
    save('exit_select',dict(best=rank[0],order=rank))
    emit('COMPLETE',rank[0])
