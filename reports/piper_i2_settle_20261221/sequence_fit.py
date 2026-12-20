"""Learn the loss, opening and returning dynamics from training-only counterfactual sequences."""
from stress_seq import *
from parent import advance
from motor_fit import met
def signs(mem,t,flags):
    return torch.cat([context(mem,t,flags[:,1]),mem[:,3:4]/35.,mem[:,4::5]],1)
def expected(sp,diverse=False):
    b=frozen(sp);bank0=bank(sp,diverse=diverse);d=bank0['d'];ep=arr(d['ep'])
    states=[];label=[];mask=[];early=[];src=[];wt=[]
    valid=arr(b['valid']);g=arr(b['j'])
    anchors=read(D/('anchors_'+sp+'_private.json'))
    for i,k in enumerate(bank0['cases']):
        j=np.flatnonzero(ep==i)
        assert len(j)==k['n']
        r=k['start'];end=k['end']
        u=np.arange(len(j));a=anchors[k['ep']]
        c=np.searchsorted(g,a['c'])
        v=np.r_[np.full(end-3,r),np.arange(c-3,c+15)]
        ok=a['clean'] and np.all(valid[v]) and np.all(np.diff(g[c-3:c+15])==1)
        mask.extend([bool(ok)]*len(j))
        # The annotation is tied to the end of the generated opening, not to a cutoff in mm.
        y=np.zeros(len(j),dtype=np.int64)
        y[:k['wait']+1]=1
        y[k['wait']+1:end]=2
        y[end:end+1]=3
        y[end+1:end+9]=4
        m=bank0['init'][i:i+1]
        src.extend(v)
        for ix,n in enumerate(j):
            states.append(m)
            new=torch.tensor([2. if ix<end else 0.])
            m=advance(m,new,d['t'][n:n+1],bank0['width'][n:n+1])
        label.extend(y);early.extend(u<end)
        wt.extend([1.]*len(j))
    st=torch.cat(states)
    assert len(st)==len(ep)
    return d,bank0['geo'],st,torch.tensor(label),torch.tensor(mask),np.array(src)
class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(65+19+5,112),nn.SiLU(),nn.Linear(112,80),nn.SiLU(),nn.Linear(80,5))
    def forward(self,g,con,p):
        return self.fc(torch.asinh(torch.cat([g,con,p],1)))
@torch.no_grad()
def context_set(sp):
    b=frozen(sp);samples=examples(sp)

    pre=module()
    def batch(x,g,s,t,block):
        flags=torch.stack([torch.ones_like(block),block],1)
        h=signs(s,t,flags)
        p=pre(g,semantics(x),h[:,:8])[0].softmax(1)
        return torch.cat([g,h,p],1)
    neg=b['valid'].bool()
    c=batch(b['x'][neg],samples['geo_all'][neg],b['before'][neg],b['t'][neg],samples['block_all'][neg])
    pairs=[]
    for extra in ([False,True]if sp=='train'else [False]):
        d,geo,mem,lab,mask,_=expected(sp,extra)
        pairs.append((batch(d['x'][mask],geo[mask],mem[mask],d['t'][mask],torch.zeros_like(d['t'][mask])),lab[mask]))
    q,yp=[torch.cat(a)for a in zip(*pairs)]
    y=torch.cat([torch.zeros(len(c),dtype=torch.long),yp])
    xx=torch.cat([c,q]);groups=torch.cat([torch.zeros(len(c),dtype=torch.long),yp+1])
    assert xx.shape[1]==89 and torch.isfinite(xx).all()
    return xx,y,groups
def forward(m,x):
    return m(x[:,:65],x[:,65:84],x[:,84:])
@torch.no_grad()
def grade(m,val):
    m.eval();x,y,g=val
    p=forward(m,x).softmax(1)
    hit=p.argmax(1)==y
    values=[]
    for i in range(6):
        sel=g==i
        values.append([int(sel.sum()),int((~hit&sel).sum()),met((1-p[sel,y[sel]]).mean())])
    danger=float(1.-p[g==0,0].amin())
    failure=met(p[(g>=2),0].mean())
    score=met(2.*danger+5.*failure+sum(j[2] for j in values))
    return dict(sets=values,natural_peak=met(danger),failure=failure,cost=score)
def cache(sp):
    p=D/('vectors_'+sp+'.pt')
    if not p.exists():
        log('construct',sp)
        a=context_set(sp)
        pack(p.name,a)
    return load(p)
def run(smoke=False):
    seed(4252,False);audit()
    x,y,g=cache('train')
    v=cache('val')
    m=Sequence()
    w=torch.zeros(len(y))
    for i,r in enumerate([.34,.10,.13,.16,.145,.125]):w[g==i]=r/(g==i).sum()
    H=12 if smoke else 1620
    idx=torch.multinomial(w,H*256,replacement=True).reshape(H,-1)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.008)
    sc=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0031,total_steps=H,pct_start=.12,final_div_factor=25.)
    best=None
    for step,j in enumerate(idx,1):
        m.train();opt.zero_grad(set_to_none=True)
        z=x[j].clone()
        z[:,:33]+=torch.randn_like(z[:,:33])*.12
        z[:,33:65]+=torch.randn_like(z[:,33:65])*.019
        z[:,65:84]+=torch.randn_like(z[:,65:84])*.011
        z[:,84:]+=torch.randn_like(z[:,84:])*.08
        logits=forward(m,z)
        loss=F.cross_entropy(logits,y[j],reduction='none')
        margin=logits[:,1:].logsumexp(1)-logits[:,0]
        confidence=F.softplus(2.-margin*torch.where(y[j]==0,-1.,1.))
        value=loss.mean()+.21*confidence.mean()+.06*confidence.topk(12).values.mean()
        value.backward()
        nn.utils.clip_grad_norm_(m.parameters(),4.,error_if_nonfinite=True)
        opt.step();sc.step()
        if step%81==0 or step==H:
            score=grade(m,v)
            if best is None or score['cost']<best['val']['cost']:
                best=dict(step=step,loss=met(value),val=score)
                params=copy.deepcopy(m.state_dict())
    res=dict(groups=torch.bincount(g),best=best,total=H,batch=256,seed=4252)
    if not smoke:
        res['sha']=pack('sequence.pt',dict(params=params,step=best['step'],parent=read(D/'motion_pick.json')['sha']))
        save('sequence_fit.json',res)
    log('PASS',res)
def opener():
    p=D/'sequence.pt'
    assert sha(p)==read(D/'sequence_fit.json')['sha']
    ck=load(p)
    assert ck['parent']==read(D/'motion_pick.json')['sha']
    m=Sequence();m.load_state_dict(ck['params'])
    return m.requires_grad_(False).eval()
if __name__=='__main__':
    run(True);run(False)
