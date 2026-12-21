"""Resolve disagreeing grasp signals by supervised residual classification, with frozen motion heads."""
from resume4 import *
class Evidence(Context):
    def __init__(self):
        super().__init__()
        n=self.extra_load(torch.zeros(1,90),torch.zeros(1,1),torch.zeros(1,2)).shape[1]
        self.balance=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
    def extra_load(self,x,age,logit):
        w=x[:,35:43];r=w[:,[0,3,5,6,7]]
        load=torch.exp(-.5*((r[:,:,None]-self.locations)/self.bw)**2).flatten(1)
        cam=(x[:,17:23]-self.contact)/self.eye
        dx=(x[:,:2]-x[:,12:14])/37.
        return torch.cat([load,(w-35.)/22.,torch.tanh((r-32.)/2.5),torch.tanh((w[:,-1:]-w[:,:4])/5.),
              torch.tanh(cam),torch.exp(-cam[:,:2]**2),x[:,25:35]-.4,torch.tanh(x[:,6:12]/self.vel),
              torch.tanh((x[:,:6]-self.origin)/self.units),torch.tanh(dx),torch.tanh(logit/6.),torch.tanh(age*3.)],1)
    def forward(self,x,age):
        a,b=self.features(x[:,:88],age)
        v=self.lift(b)
        raw=torch.cat([self.grasp(torch.cat([a,x[:,88:90]*2.],1)),self.recover(b)],1)
        inc=self.balance(self.extra_load(x,age,raw))
        return torch.cat([self.reach(a)*self.scale,v[:,:6]*self.scale,v[:,6:7],raw+inc],1)
def evidence_model(name):
    if name==readj('locked_resume')['selected']:return getmodel(name)
    m=Evidence()
    m.load_state_dict(load(D/(name+'.pt'))['weights'])
    return m.eval().requires_grad_(False)
def artificial(d,a,rng,npairs=44000):
    x=cues(d)['x'];t=a['offset']
    ids=np.flatnonzero(a['clean']&(t>=3)&(t<=39)&(d['goal']==1))
    k=rng.choice(ids,npairs)
    z=x[k].copy();n=len(k)
    age=rng.uniform(.03,1.42,n).astype('f')
    arr=age[:,None]-np.arange(7,-1,-1)[None,:]/30.
    done=rng.uniform(.20,.53,n)
    w=rng.uniform(29.35,31.15,(n,1))+rng.normal(0,.085,(n,8))
    w+=(rng.uniform(53.,64.,(n,1))-w)*np.clip(1.-arr/done[:,None],0.,1.)
    # Match identical synthetic aperture sequences with different relative pose/visual evidence.
    z[:,35:43]=w
    z[:,17:19]+=rng.normal(0,1.6,(n,2))
    bad=z.copy();ang=rng.uniform(-np.pi,np.pi,n);off=rng.uniform(27.,81.,n)
    move=np.c_[np.cos(ang),np.sin(ang)]*off[:,None]
    for j in [17,23]:bad[:,j:j+2]+=move[:,::-1]
    bad[:,25:35]*=rng.uniform(.05,.75,(n,1))
    shift=rng.uniform(size=n)<.74
    bad[shift,:2]+=move[shift]
    bad[:,6:12]*=rng.uniform(0.,1.,(n,1))
    invisible=rng.uniform(size=n)<.15
    bad[invisible,17:25]=[106,117,0,0,0,0,106,117]
    # The controlled no-contact case asks to open without repeated closures.
    # Aligned moving and visually retained examples keep their original hold label.
    eps=1./(1.+np.exp(-np.clip((age-done-.09)/.025,-25.,25.)))
    label=np.c_[np.zeros(n),eps]
    truth=np.c_[np.zeros(n),np.zeros(n)]
    # Examples derived from aligned motion; retain reduced weight on uncertain views.
    conf=np.exp(-.5*(((z[:,17]-109.)/17.)**2+((z[:,18]-118.)/12.)**2))
    # Additional contrast: reopening feedback and actual plausible load from the same positive samples.
    natural=x[k].copy()
    widths=rng.uniform(32.05,36.4,(n,1))+rng.normal(0,.20,(n,8))
    natural[:,35:43]=widths
    return np.vstack([z,bad,natural,x[k]]),np.tile(age,4),np.vstack([truth,label,truth,truth]).astype('f'),np.vstack([
           np.c_[eps,.75*conf],np.c_[eps,np.ones(n)],np.zeros((n,2)),np.zeros((n,2))]).astype('f')
def train():
    seed(811,False);torch.set_num_threads(3)
    d,a=bank('train')
    assert np.unique(d['ep']).size==50
    parent=readj('locked_resume')['selected']
    model=getmodel(parent)
    x,t,target,focus=artificial(d,a,np.random.default_rng(7364))
    ix=np.flatnonzero(a['clean'])
    extra=cues(d)['x'][ix]
    n=len(extra)
    x=np.vstack([x,extra]);t=np.r_[t,a['elapsed'][ix].clip(0.).astype('f')]
    target=np.vstack([target,np.zeros((n,2),'f')]);focus=np.vstack([focus,np.zeros((n,2),'f')])
    logits=torch.from_numpy(np.concatenate([run_logits(model,x[k],t[k])[:,13:15]for k in np.array_split(np.arange(len(x)),42)]))
    base=model.state_dict()
    for name,wt in [('paired',.6),('consistent',1.5),('jointview',3.2)]:
        seed(811,False);torch.set_num_threads(3)
        net=Evidence()
        net.load_state_dict(base,strict=False)
        net.requires_grad_(False);net.balance.requires_grad_(True)
        inputs=net.extra_load(torch.from_numpy(x),torch.from_numpy(t)[:,None],logits)
        tags=torch.from_numpy(target);focusw=torch.from_numpy(focus.copy())
        focusw[:44000,1]*=wt
        s=focusw.sum(1)==0.
        distill=s.float()[:,None]
        opt=torch.optim.AdamW(net.balance.parameters(),lr=.003,weight_decay=.016)
        rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1800,eta_min=.00018)
        report=[];saved=[];t0=time.monotonic()
        for k in range(1,1801):
            j=torch.randint(len(x),(384,))
            opt.zero_grad(set_to_none=True)
            a1=net.balance(inputs[j]);pred=logits[j]+a1
            loss=F.binary_cross_entropy_with_logits(pred,tags[j],reduction='none')
            regular=a1.square()*.00015+distill[j]*a1.square()*.025
            obj=(loss*focusw[j]+regular).mean()
            obj.backward()
            if k==1:assert all(q.grad is not None and torch.isfinite(q.grad).all()for q in net.balance.parameters())
            opt.step();rate.step()
            if k%450==0:
                assert torch.isfinite(obj)
                nm=name+'_%04d'%k
                state=net.state_dict()
                assert all(torch.equal(v,state[p])for p,v in base.items())
                assert not (D/(nm+'.pt')).exists()
                h=pack(nm,dict(weights=state,seed=811,steps=k))
                check=evidence_model(nm)
                assert torch.equal(net.balance(inputs[j]),check.balance(inputs[j]))
                report.append(dict(step=k,loss=float(obj.detach()),seconds=round(time.monotonic()-t0,3)))
                saved.append(dict(name=nm,step=k,digest=h))
        log(name,report[-1])
        save('trained_'+name,dict(id=name,parent=parent,version='residual_load',seed=811,steps=1800,batch=384,count=50,windows=len(ix),
           weights=saved,examples=digest(x),focus=digest(focusw.numpy()),trajectory=report,finite_gradients=True,restored=True))
def assess(m,d,a):
    # Same command history and shifted observations in a separate split.
    r=np.flatnonzero(a['clean']&(a['offset']>=11)&(a['offset']<=23))
    x=d['x'][r].copy();age=np.full(len(r),.62)
    x[:,35:43]=30.
    loaded=x.copy();loaded[:,35:43]=34.
    blank=x.copy()
    blank[:,[17,23]]-=38.
    blank[:,25:35]*=.15
    blank[:,1]-=42.
    j=run_logits(m,x,age)
    b=run_logits(m,blank,age)
    h=run_logits(m,loaded,age)
    opened=run_logits(m,x,np.zeros(len(r)))
    return dict(n=len(r),mixed_open=sum(j[:,14]>0),mixed_reclose=sum(opened[:,13]>0),empty_reopen=sum(b[:,14]>0),loaded_open=sum(h[:,14]>0))
def choose():
    seed(525,False);d,a=bank('val');d=cues(d);res={}
    first=readj('locked_resume')['selected']
    models=[first]+[u['name']for k in ('paired','consistent','jointview')for u in readj('trained_'+k)['weights']]
    for name in models:
        m=evidence_model(name)
        v=sweep(m,d,a)
        check=assess(m,d,a)
        skip=check_skip(m,d,a)
        probe=challenge(m,d,a)
        score2=score(v)-12.*probe['wrong']/probe['occluded']+3.*probe['positive']/probe['centered']+12.*skip['resume']/skip['n']
        newscore=score2+(16*check['empty_reopen']-8*check['mixed_open']-9*check['mixed_reclose']-20*check['loaded_open'])/check['n']
        res[name]=dict(original_score=score(v),score=round(float(newscore),6),contrast=check,skip=skip,probe=probe,sha=sha(D/(name+'.pt')))
        log(name,round(newscore,3),check)
    winner=max(res,key=lambda k:res[k]['score'])
    assert winner!=first
    save('locked_evidence',dict(selected=winner,parent=first,assessment=res,sha=res[winner]['sha'],
        selection='validation only after conflicting-sensor diagnostic',settings=readj('audit')['settings'],
        sources={p.name:sha(p)for p in sorted(D.glob('*.py'))}))
    log('winner',winner)
if __name__=='__main__':
    train()
    choose()
