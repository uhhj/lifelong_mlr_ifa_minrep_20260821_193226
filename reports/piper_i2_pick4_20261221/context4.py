"""Refine only the new grasp readout with causal A23 context. No changes to earlier stages."""
from scores4 import *
def cues(d):
    x=np.c_[d['x'][:,:88],(d['route']-3)/2.,(d['goal']==1).astype('f')].astype('f')
    return dict(d,x=x)
class Context(Pick):
    def __init__(self):
        super().__init__()
        n=self.grasp[0].in_features
        self.grasp=nn.Sequential(nn.Linear(n+2,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
              nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def extra(self,x):
        a,_=self.features(x[:,:88],x[:,:1]*0)
        return torch.cat([a,x[:,88:90]*2.],1)
    def forward(self,x,age):
        a,b=self.features(x[:,:88],age)
        r=self.reach(a)*self.scale
        z=self.lift(b)
        return torch.cat([r,z[:,:6]*self.scale,z[:,6:7],self.grasp(torch.cat([a,x[:,88:90]*2.],1)),self.recover(b)],1)
def getmodel(name):
    z=load(D/(name+'.pt'))
    isextra=z['weights']['grasp.0.weight'].shape[1]==Context().grasp[0].in_features
    m=Context()if isextra else Pick()
    m.load_state_dict(z['weights'],strict=True)
    return m.eval().requires_grad_(False)
def train_close(parent='return_2100',seedid=6330,augment=None,variants=None):
    seed(seedid)
    d,a=bank('train');z=sample(d,a,'return',seed=7491,reps=20,cues=True)
    z=z[z[:,100]>0]
    x=np.c_[z[:,:88],z[:,104:106]]
    y=z[:,97];w=z[:,100]
    source=z[:,103]
    locked=restore(parent)
    base=locked.state_dict()
    teacher=readj('validation')['candidates'][parent]
    assert sha(D/(parent+'.pt'))==teacher['sha']
    if variants is None:variants=[('link',.15,.19),('align',.48,.085),('tempo',.73,.025)]if not augment else [('patch',.73,.025),('joint',.69,.06),('depth',.62,.115)]
    for variant,lag,drop in variants:
        t=time.monotonic();seed(seedid)
        rng=np.random.default_rng(seedid)
        xx=x.copy()
        lab=y.copy()
        # Distil when the parent proposes grasping, but never erase a misalignment label.
        positive=(source<=1)&(y>0.)
        lab[positive]*=(1.-lag)+lag*xx[positive,89]
        # Teach rejection of unsupported proposals even when the earlier readout requests close.
        flip=(source>=2)&(rng.random(len(z))<.55)
        xx[flip,88]=rng.choice([.5,1.],int(sum(flip)))
        xx[flip,89]=1.
        idx=rng.random(len(z))<drop
        xx[idx,88:90]=0.
        # Reduce dependence on the exact demonstration wrist position and the speed of jaw feedback.
        alias=(source<=1)&(rng.random(len(z))<.38)
        xx[alias,35:43]=55.+rng.normal(0,.25,(sum(alias),8))
        model=Context()
        model.load_state_dict({k:v for k,v in base.items()if not k.startswith('grasp.')},strict=False)
        model.requires_grad_(False).cuda();model.grasp.requires_grad_(True)
        ww=w.copy()
        if augment:xx,lab,ww=augment(variant,xx,lab,ww,rng,source)
        block=model.extra(tensor(xx));label=tensor(lab);wt=tensor(ww)
        assert not block.requires_grad
        opt=torch.optim.AdamW(model.grasp.parameters(),lr=.0018,weight_decay=.017,fused=True)
        nstep=1800
        rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,nstep,eta_min=.0001)
        logvals=[];saved=[]
        for k in range(1,nstep+1):
            sel=torch.randint(len(lab),(384,),device='cuda')
            opt.zero_grad(set_to_none=True)
            q=model.grasp(block[sel])[:,0]
            cost=F.binary_cross_entropy_with_logits(q,label[sel],weight=wt[sel])
            cost.backward()
            if k==1:assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.grasp.parameters())
            opt.step();rate.step()
            if k==1 or k%450==0:
                assert torch.isfinite(cost)
                logvals.append(dict(step=k,cost=float(cost.detach()),peak_mib=int(torch.cuda.max_memory_reserved()/2**20),seconds=round(time.monotonic()-t,2)))
            if k%450==0:
                state={k:v.cpu()for k,v in model.state_dict().items()}
                assert all(torch.equal(v,base[k])for k,v in state.items()if not k.startswith('grasp.'))
                name=variant+'_%04d'%k
                assert not (D/(name+'.pt')).exists()
                h=pack(name,dict(weights=state,steps=k,seed=seedid))
                clone=getmodel(name).cuda()
                with torch.no_grad():
                    assert torch.equal(clone.grasp(block[sel]),model.grasp(block[sel]))
                saved.append(dict(name=name,digest=h,step=k))
        save('trained_'+variant,dict(id=variant,version='grasp_context',parent=parent,weights=saved,trajectory=logvals,examples=digest(xx),labels=digest(lab),
            lag=lag,drop=drop,seed=seedid,steps=nstep,count=50,windows=sum(a['clean']),batch=384,finite_gradients=True,restored=True))
        log(variant,logvals[-1])
def judge_more(ids,label='context_val'):
    seed(8300,False)
    d,a=bank('val');d=cues(d);res={}
    for variant in ids:
        for s in readj('trained_'+variant)['weights']:
            k=s['name']
            assert s['digest']==sha(D/(k+'.pt'))
            m=getmodel(k)
            v=sweep(m,d,a);res[k]=dict(score=score(v),metrics=v,sha=s['digest'])
            log(report_one(k,v))
    winner=max(res,key=lambda k:res[k]['score'])
    save(label,dict(split='val',candidates=res,best=winner))
    log('best',winner)
if __name__=='__main__':
    train_close()
    judge_more(['link','align','tempo'])
