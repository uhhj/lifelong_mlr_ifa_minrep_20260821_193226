"""Auxiliary decisions on a frozen M3 with a causal path summary.
Real examples are restricted to the original 50 training episodes.
"""
from baseline import *
import torch,cv2
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
def screen(v,rand=None):
    # Upper and lower wrist regions both change under crop translations.
    im=v.transpose(1,2,0)
    if rand is not None:
        dx,dy=rand.uniform([-16,-11],[16,11])
        im=cv2.warpAffine(im,np.float32([[1,0,dx],[0,1,dy]]),(192,144),borderMode=cv2.BORDER_REFLECT_101)
    small=cv2.resize(im,(9,7),interpolation=cv2.INTER_AREA).astype(float)
    grey=small.mean(2)
    return np.r_[((grey-grey.mean())/85).ravel(),((small[:,:,0]-small[:,:,2])/55).ravel()]
def features(x,v,w,low,im):
    a=w[:,-1]
    delta=a-w[:,0]
    return np.c_[(x-[214,135,65])/[42,77,55],(x[:,1]-183)/35,(x[:,2]-72)/23,
        v/[17,19,18],np.abs(v)/18,(low-10)/40,(x[:,1]-low)/120,(a-31)/15,
        delta/21,(a-w[:,-4])/10,(a-w[:,-2])/4,w.min(1)/33,w.max(1)/40,
        np.exp(-.5*((a[:,None]-np.arange(5,65,5))/4)**2),im*.23]
def network(n):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Dropout(.12),nn.Linear(128,80),
        nn.SiLU(),nn.Linear(80,8+3+3))
def train4():
    seed=463
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    rows=[]
    assert [sum(m['split']==n for m in marks) for n in ['train','val','test']]==[50,8,8]
    for m in train:
        ix=windows(m)
        low=np.minimum.accumulate(positions(np.arange(m['start'],m['stop']))[:,1])
        d=ix-m['second'][-1]
        c=ix-m['close']
        # A return near the demonstrated pregrasp; only synthetic misses use it.
        pre=positions([m['close']-12])[0]
        rows.append((ix,d,c,ix-m['push'],low[ix-m['start']],phase(m,ix),
            np.broadcast_to(pre,(len(ix),3))))
    ix,d,c,push,low,ph,pre=map(np.concatenate,zip(*rows))
    assert len(np.unique(ix))==len(ix)==20202
    x=positions(ix)
    v=x-positions(ix-7)
    w=state[ix[:,None]+np.arange(-7,1),6].astype(float)
    im=np.stack([screen(images[j,1])for j in ix])
    def take(j,mode):
        n=len(j)
        pose=x[j].copy()
        vel=v[j].copy()
        width=w[j].copy()
        path=low[j].copy()
        picture=im[j].copy()
        relative=d[j,None]+np.arange(8)
        rel=((relative>=0)&(push[j,None]+np.arange(8)<0)).astype(float)
        kind=np.zeros(n,dtype=int) # normal / closing in motion / empty and recover
        target=pre[j]-pose
        if mode!='clean':
            pose+=rng.normal(0,[4,4,3],(n,3))
            path+=rng.normal(0,3,n)
            vel+=rng.normal(0,[1.7,1.7,1.8],(n,3))
            width+=rng.normal(0,1,(n,1))
            width+=rng.uniform(-10,2,(n,1))*np.clip((width-42)/22,0,1)
            picture=np.stack([screen(images[k,1],rng) for k in ix[j]])
            # Appearance randomization and occasional replacement of visual context.
            picture*=rng.uniform(.72,1.23,(n,1))
            mix=rng.random(n)
            picture[mix<.2]=0
            replace=(mix>=.2)&(mix<.42)
            picture[replace]=im[rng.choice(np.flatnonzero(abs(d)<30),int(replace.sum()))]
        if mode in ('lag','carry'):
            width[:]=rng.uniform(31.5,40.5,(n,1))+rng.normal(0,.09,(n,8))
            if mode=='lag':
                # Width unchanged after intended release. Keep that intent
                # even when the real trajectory has already lifted away.
                source=rng.choice(np.flatnonzero((d>=-6)&(d<=2)),n)
                pose=x[source]+rng.normal([0,0,-6],[7,6,8],(n,3))
                vel=rng.normal([0,.4,-1.8],[2,2,3],(n,3))
                path=low[source]+rng.normal(0,4,n)
                rel[:]=1.
        if mode in ('miss','moving','hold'):
            path=low[j]+rng.normal(0,2,n)
            if mode=='miss':
                kind[:]=2
                width[:]=rng.uniform(4.5,8.5,(n,1))+rng.normal(0,.12,(n,8))
                width+=rng.uniform(0,20,(n,1))*np.linspace(1,0,8)[None,:]**2
                pose+=rng.normal([0,-9,-4],[9,11,6],(n,3))
                target=pre[j]-pose
            elif mode=='moving':
                kind[:]=1
                # Moving through the handle-width region in either direction.
                closing=rng.random(n)<.55
                finish=rng.uniform(10,23,(n,1))
                start=np.where(closing[:,None],rng.uniform(25,54,(n,1)),rng.uniform(4,8,(n,1)))
                width[:]=start+(finish-start)*np.linspace(0,1,8)
            else:
                width[:]=rng.uniform(10.5,17,(n,1))+rng.normal(0,.14,(n,8))
        wt=1+1.8*np.exp(-.5*(d[j]/13)**2)
        return features(pose,vel,width,path,picture),rel,kind,target,wt
    pool=[take(np.arange(len(ix)),mode)for mode in ('clean','aug')]
    def add(mask,count,mode):pool.append(take(rng.choice(np.flatnonzero(mask),count),mode))
    add((d>=0)&(d<=30)&(push<0),4100,'lag')
    add((d<0)&(d>=-68)&(ph==5),5200,'carry')
    add((c>=7)&(c<24),3100,'miss')
    add((c>=6)&(c<26),3700,'moving')
    add((c>=13)&(c<47)&(ph==2),3400,'hold')
    data,rel,kind,prexy,weight=map(np.concatenate,zip(*pool))
    center=data.mean(0)
    scale=data.std(0)+.13
    scale[30:]+=0.33
    X=torch.tensor((data-center)/scale,dtype=torch.float32)
    R=torch.tensor(rel,dtype=torch.float32)
    K=torch.tensor(kind,dtype=torch.long)
    T=torch.tensor(prexy/32,dtype=torch.float32)
    wt=torch.tensor(weight,dtype=torch.float32)
    model=network(X.shape[1])
    def loss(j):
        y=model(X[j])
        decision=F.binary_cross_entropy_with_logits(y[:,:8],R[j],reduction='none').mean(1)
        event=F.cross_entropy(y[:,8:11],K[j],reduction='none')
        retry=F.smooth_l1_loss(y[:,11:],T[j],reduction='none').mean(1)
        return (wt[j]*decision+.8*event+.7*retry*(K[j]==2)).mean()
    trial=loss(torch.randperm(len(X))[:96])
    trial.backward()
    assert torch.isfinite(trial) and all(torch.isfinite(v.grad).all()for v in model.parameters())
    print('smoke',trial.item(),len(data),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0015)
    trace=[]
    for epoch in range(24):
        if epoch==16:opt.param_groups[0]['lr']=.0005
        tot=0.
        for j in torch.randperm(len(data)).split(512):
            opt.zero_grad(set_to_none=True)
            value=loss(j)
            value.backward()
            opt.step()
            tot+=float(value.detach())*len(j)
        trace.append(tot/len(data))
        if epoch%6==5:print(epoch+1,trace[-1],flush=True)
    torch.save(model.eval().state_dict(),here/'heads.pt')
    np.savez(here/'normal.npz',center=center,scale=scale)
    dump('fit.json',dict(seed=seed,original=len(ix),episodes=50,examples=len(X),smoke=trial.item(),
                          train_loss=trace,synthetic_counts=dict(lag=4100,carry=5200,miss=3100,moving=3700,hold=3400)))
if __name__=='__main__':train4()
