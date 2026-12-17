"""Auxiliary I2 transition heads, fitted exclusively on train episodes."""
from inputs import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)

def design(uv):
    return np.c_[np.ones(len(uv)),uv-[75,72]]

def projection(u,y):
    x=design(u)
    wt=np.ones(len(u))
    for _ in range(8):
        beta=np.linalg.solve(x.T@(x*wt[:,None])+np.diag([0,2,2]),(x.T*wt)@y)
        wt=1/np.sqrt(1+(np.linalg.norm(y-x@beta,axis=1)/10)**2)
    return beta

def feats(x,v,rows,history,goal):
    # Feedback, velocity, current opening, intent history and wrist appearance.
    a=rows[:,:,6]
    w=a[:,-1]
    return np.c_[(x-[220,40,35])/[50,100,45],v/20,
        (goal-x[:,:2])/45,((goal-x[:,:2])/30)**2,
        (w-35)/20,(w-a[:,0])/18,(w-a[:,-4])/12,
        np.exp(-.5*((w[:,None]-np.arange(5,76,10))/6)**2),history*2,
        np.abs(w-35)/18]

def network(n):
    return nn.Sequential(nn.Linear(n,112),nn.SiLU(),nn.Dropout(.08),
                  nn.Linear(112,80),nn.SiLU(),nn.Linear(80,8+9+2+24))

def history_matrix(ix,m):
    # Labels are used only for the past of training examples.
    past=ix[:,None]+np.arange(-48,0)
    ok=(past>=m['start']) & valid[past] & ~np.logical_or.accumulate(gap[past][:,::-1],axis=1)[:,::-1]
    closed=np.isin(phase(m,past),[1,2,4,5,7]) & ok
    return np.stack([closed[:,-u:].mean(1) for u in (1,8,24,48)],1)

def fit():
    torch.manual_seed(411)
    rng=np.random.default_rng(411)
    src=dataset()
    use=np.array([k for k,m in enumerate(marks)if m['split']=='train'])
    assert len(use)==50 and len(marks)==66
    uv=src['uv'][use]
    y=positions([marks[k]['second'][0]for k in use])[:,:2]
    beta=projection(uv,y)
    # Cross-fitted visual targets; no same-episode closure location in training observations.
    tables=[]
    for rank,k in enumerate(use):
        m=marks[k]
        take=src['owner']==k
        ix=src['idx'][take]
        assert np.array_equal(ix,windows(m))
        cut=np.arange(len(use))!=rank
        dest=design(uv[rank:rank+1])@projection(uv[cut],y[cut])
        tables.append((ix,src['ws'][take],phase(m,ix),
            np.isin(phase(m,ix[:,None]+np.arange(8)),[1,2,4,5,7]),
            history_matrix(ix,m),np.tile(dest,(len(ix),1)),np.tile(y[rank],(len(ix),1)),
            ix-m['release'],ix-m['second'][0],ix-m['second'][-1]))
    ix,ws,ph,jaw,hist,goal,actual,dr,dc,dv=map(np.concatenate,zip(*tables))
    assert len(ix)==20202 and np.isfinite(goal).all()
    rows=state[ix[:,None]+np.arange(-7,1)].astype(float)
    x=positions(ix)
    velocity=x-positions(ix-7)
    delta=positions(ix[:,None]+np.arange(1,9))-x[:,None]
    n=len(ix)
    print('indexed',n,'coordinate fit',beta.round(3),flush=True)
    def samples(indices,mode):
        j=indices
        a=x[j].copy()
        v=velocity[j].copy()
        widths=rows[j].copy()
        h=hist[j].copy()
        u=goal[j].copy()
        gr=jaw[j].copy()
        st=ph[j].copy()
        future=delta[j].copy()
        visual=ws[j].copy()
        sz=len(j)
        d=dc[j]
        if mode=='real':
            # Compensate for physical differences between demonstrated and deployed open widths.
            shift=rng.normal(-6,4,(sz,1))
            widths[:,:,6]+=shift*np.clip((widths[:,:,6]-40)/20,0,1)
            h+=rng.normal(0,.07,h.shape)
        if mode=='release':
            # Opening after a release can lag across more than one action block.
            h[:,0]*=.5
            lag=rng.integers(4,27,(sz,1))
            progress=np.clip((dr[j,None]+np.arange(-7,1)-lag)/18,0,1)
            widths[:,:,6]=rng.uniform(12,21,(sz,1))+(55-16)*progress
            h+=rng.normal(0,.04,h.shape)
        if mode=='offcenter':
            # Counterfactual shifted goal: teach correction with open jaws
            # rather than extrapolating the demonstrated squeeze.
            theta=rng.uniform(-np.pi,np.pi,sz)
            jitter=rng.uniform(22,63,(sz,1))*np.c_[np.sin(theta),np.cos(theta)]
            u=actual[j]+jitter
            visual=ws[rng.choice(np.flatnonzero((dc>=-30)&(dc<0)),sz)]
            widths[:,:,6]=rng.uniform(50,72,(sz,1))
            st[:]=3
            gr[:]=False
            new_dist=u-a[:,:2]
            future[:,:,:2]=np.arange(1,9)[None,:,None]/8*new_dist[:,None]*.42
            future[:,:,2]=np.arange(1,9)[None,:]/8*(15-a[:,2:3])*.33
        if mode=='shift':
            # Retarget an approach to another training position. Do not shift
            # recorded images: drop the inconsistent wrist cue on these examples.
            jitter=rng.normal(0,[13,23],(sz,2))
            visual=ws.mean(0)[None].repeat(sz,0)
            u+=jitter
            frac=np.exp(-np.maximum(-d,0)/32.)[:,None,None]
            future[:,:,:2]+=np.arange(1,9)[None,:,None]/8*frac*jitter[:,None]*.57
            widths[:,:,6]=rng.normal(55,3,(sz,1))
        if mode=='empty':
            # Synthetic missed pickup. Open and approach the pre-grasp region again.
            widths[:,:,6]=rng.uniform(4,10,(sz,1))
            h[:,:2]=1
            visual=ws[rng.choice(np.where((dc<0)&(dc>=-30))[0],size=sz)]
            st[:]=8
            gr[:]=False
            recovery=np.c_[actual[j],np.full(sz,48.)]-a
            future=np.arange(1,9)[None,:,None]/8*.32*recovery[:,None]
        if mode=='held':
            widths[:,:,6]=rng.normal(35,3,(sz,1))
        vec=np.c_[feats(a,v,widths,h,u),visual]
        weight=1+2.5*np.exp(-.5*(dr[j]/14)**2)+2*np.exp(-.5*(d/12)**2)
        return vec,gr,st,actual[j]-a[:,:2],future,weight

    all_data=[samples(np.arange(n),'normal'),samples(np.arange(n),'real')]
    def augment(mask,count,mode):
        all_data.append(samples(rng.choice(np.flatnonzero(mask),count),mode))
    augment((dr>=0)&(dr<38),3200,'release')
    augment((dc>=-60)&(dc<0),4000,'shift')
    augment((dc>=-19)&(dc<=0),1800,'offcenter')
    augment((dc>=7)&(dc<=36)&(ph==5),2600,'empty')
    augment(ph==5,1600,'held')
    vec,gr,st,offset,future,weight=map(np.concatenate,zip(*all_data))
    center=vec.mean(0)
    scale=vec.std(0)+.12
    X=torch.tensor((vec-center)/scale,dtype=torch.float32)
    sy=torch.tensor(st,dtype=torch.long)
    ty=torch.tensor(gr,dtype=torch.float32)
    pos=torch.tensor(offset/35,dtype=torch.float32)
    motion=torch.tensor(future.reshape(len(vec),24)/20,dtype=torch.float32)
    wt=torch.tensor(weight,dtype=torch.float32)
    model=network(X.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    def loss(j):
        out=model(X[j])
        a=F.binary_cross_entropy_with_logits(out[:,:8],ty[j],reduction='none').mean(1)
        b=F.cross_entropy(out[:,8:17],sy[j],reduction='none')
        c=F.smooth_l1_loss(out[:,17:19],pos[j],reduction='none').mean(1)
        m=F.smooth_l1_loss(out[:,19:],motion[j],reduction='none').mean(1)
        return (wt[j]*(a+.46*b+1.6*m+1.5*c*((sy[j]==3)|(sy[j]==4)))).mean()
    smoke=loss(torch.arange(64))
    assert torch.isfinite(smoke)
    smoke.backward()
    assert all(torch.isfinite(v.grad).all()for v in model.parameters())
    print('smoke',smoke.item(),flush=True)
    trace=[]
    for epoch in range(25):
        total=0.
        if epoch==18:opt.param_groups[0]['lr']=.00045
        for j in torch.randperm(len(vec)).split(512):
            opt.zero_grad(set_to_none=True)
            value=loss(j)
            value.backward()
            opt.step()
            total+=float(value.detach())*len(j)
        trace.append(total/len(vec))
        if epoch%6==0:print('epoch',epoch+1,trace[-1],flush=True)
    torch.save(model.eval().state_dict(),root/'heads.pt')
    np.savez(root/'norm.npz',center=center,scale=scale,beta=beta,uv=np.median(uv,0))
    save('training.json',dict(real=n,train_episodes=len(use),total=len(vec),phases=np.bincount(st).tolist(),
        loss=trace,smoke=float(smoke.detach()),map=field(beta),crossfit_mm=stat(np.linalg.norm(goal-actual,axis=1)),
        source='50 train only; synthetic misses, lag and retargeting'))
if __name__=='__main__':
    fit()
