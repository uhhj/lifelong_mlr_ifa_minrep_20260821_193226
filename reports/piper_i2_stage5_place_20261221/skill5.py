"""Fifth skill. The frozen incremental representation and the frozen A23 score stream are inputs.
The network predicts an arm displacement per phase and a probability over four outcomes.
There is no runtime position, width or elapsed-time cutoff."""
from geometry5 import *
PHASES=['carry','open_wait','depart','push']
WIDTH=np.array([30.,55.,55.,5.])
ENCODE={30:0,55:1,5:2}
def embedded(v,w,goal,base,prior):
    # v: pose history at indices 0,4,7. Rotation is scaled to 100 mm/rad.
    p=v[:,2];d=p-goal
    return np.c_[d,p-v[:,1],p-v[:,0],goal,base,prior,w,w[:,7]-w[:,0],
            np.linalg.norm(d[:,:2],axis=1),np.linalg.norm(d[:,:3],axis=1),np.abs(d[:,:3]),
            np.min(w,1),np.max(w,1)]
def pack_input(hist,ww,goal,base,scores,prior,visual):
    return np.c_[embedded(hist,ww,goal,base,scores),np.eye(3)[prior],visual].astype('f')
def dense(b):
    return pack_input(b['prev'],b['q'][:,:,6],b['goal'][b['ep']],b['base'],b['scores'],np.zeros(len(b['j']),int),b['visual'])
VISION=196
TRANS=3
GEO=49
SCALE=np.array([8,12,9,3.5,4.5,4.5],dtype='f')
def stats(b):
    x=dense(b)[b['valid']]
    assert x.shape[1]==GEO+TRANS+VISION,x.shape
    mu,sig=x.mean(0),x.std(0)
    sig=np.sqrt(sig**2+.1)
    mu[GEO:GEO+3]=0
    sig[GEO:GEO+3]=1.
    return mu,sig
class Skill(nn.Module):
    def __init__(self,mu,sig,vision,drop):
        super().__init__()
        self.register_buffer('mean',torch.tensor(mu,dtype=torch.float32))
        self.register_buffer('dev',torch.tensor(sig,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(SCALE))
        self.register_buffer('width',torch.tensor(WIDTH,dtype=torch.float32))
        self.visual=nn.Sequential(nn.Dropout(drop),nn.Linear(196,48),nn.SiLU(),nn.Linear(48,24),nn.Tanh())
        self.backbone=nn.Sequential(nn.Linear(76,192),nn.SiLU(),nn.Linear(192,160),nn.SiLU(),nn.Linear(160,112),nn.SiLU())
        self.spatial=nn.Sequential(nn.Linear(112,96),nn.SiLU(),nn.Linear(96,24))
        self.phase=nn.Sequential(nn.Linear(112,80),nn.SiLU(),nn.Linear(80,4))
        self.vision=float(vision)
    def forward(self,x):
        q=(x-self.mean)/self.dev
        a=self.visual(q[:,52:])*self.vision
        h=self.backbone(torch.cat([q[:,:52],a],1))
        return self.spatial(h).reshape(-1,4,6)*self.scale,self.phase(h)
def decide(aa,s):
    p=torch.softmax(s,1)
    # The same 55 mm code is used for both opening and withdrawing.
    v=torch.sum(p[:,:,None]*aa,1)
    c=torch.stack((p[:,0],p[:,1]+p[:,2],p[:,3]),dim=1).argmax(1)
    return v,c,p
def real(b,rng,idx,augment):
    phase=b['phase'][idx].copy()
    prev=np.choose(phase,[0,1,1,2])
    e=b['ep'][idx];j=b['j'][idx]
    stamp=b['landmarks'][e]
    n=len(j)
    h=b['prev'][idx].copy();goal=b['goal'][e].copy()
    dt=j-stamp[:,3];dp=j-stamp[:,6]
    prev[(dt>=0)&(dt<rng.integers(1,10,n))]=0
    prev[(dp>=0)&(dp<rng.integers(1,9,n))]=1
    w=b['q'][idx,:,6].copy()
    desired=b['teacher'][idx].copy()
    # Recenter part of training at the estimated reachable destination.
    if augment:
        h+=((goal-b['reference'][e])*(np.exp(-.5*(dt/31)**2)*rng.uniform(.05,1.,n))[:,None])[:,None,:]
        # Wrist and measured-width variability from the demonstration range.
        w+=rng.normal(0,.9,(n,1))+rng.normal(0,.2,(n,8))
        h+=rng.normal(0,[2.2,2.4,2.2,.8,.8,.8],(n,1,6))
    weight=np.choose(phase,[1.2,2.5,1.45,.4])
    weight+=2.*(np.abs(dt)<=6)+1.5*(np.abs(dp)<=5)
    return h,w,goal,prev,phase,desired,weight
def delayed(b,rng,idx,decl):
    # Delay augmentation simulates a command already issued while a block is still between the fingers.
    e=b['ep'][idx];n=len(e);g=b['goal'][e]
    h=b['prev'][idx].copy()
    # Include off-centre and moving observations, even large displacements.
    h+=rng.normal(0,[30,27,18,3,3,3],(n,1,6))
    w0=rng.normal(34.5,1.4,(n,1))
    height=rng.uniform(0.,16.,(n,1))*rng.beta(.45,.9,(n,1))
    w=w0+height*np.linspace(.25,1.,8)+rng.normal(0,.18,(n,8))
    h+=rng.normal(0,2,(n,1,6))*np.linspace(-1,0,3)[None,:,None]
    return h,w,g,np.ones(n,int),np.ones(n,int),np.zeros((n,6)),np.full(n,decl)
def recover(b,rng,idx,profile):
    # Learn a field around successful drops. Perturbations and endpoint labels are training-only.
    e=b['ep'][idx];n=len(e);g=b['goal'][e]
    offset=rng.normal(0,1,(n,6))*np.array([33,29,19,5,5,6])
    offset[:,2]+=rng.uniform(-2.,24.,n)
    scale=np.linalg.norm(offset[:,:2],axis=1)
    v=rng.normal(0,[3.,3.,3.,1.7,1.7,1.7],(n,6))
    h=g[:,None,:]+offset[:,None,:]+v[:,None,:]*np.array([-2.,-1.,0])[None,:,None]
    w=rng.normal(34.2,1.35,(n,1))+rng.normal(0,.23,(n,8))
    truth=(scale<profile[0])&(abs(offset[:,2])<profile[1])
    # A continuous clearance arc inferred from the lift and landing height difference.
    zclear=profile[2]*(1-np.exp(-np.square(scale/52.)))
    desired=-.175*offset-.10*v
    desired[:,2]=.185*(zclear-offset[:,2])-.11*v[:,2]
    desired[:,3:]*=.55
    desired[truth]=0.
    return h,w,g,np.zeros(n,int),truth.astype(int),desired,np.where(truth,4.,1.8)
def depart(b,rng,idx):
    # After measured opening, match the first demonstrated upward stretch.
    n=len(idx);g=b['goal'][b['ep'][idx]]
    h=b['prev'][idx].copy()+rng.normal(0,[14,11,8,2,2,2],(n,1,6))
    gprev=np.ones(n,int)
    final=rng.uniform(52.5,62.,(n,1))
    w=final-rng.uniform(0.,17.,(n,1))*np.linspace(1.,0.,8)
    v=b['teacher'][idx].copy()
    return h,w,g,gprev,np.full(n,2),v,np.full(n,1.6)
def assembly(b,idx,parts,rng,noise):
    hist,w,goal,prev,kind,target,wgt=parts
    base=b['base'][idx].copy();prior=b['scores'][idx].copy()
    eye=b['visual'][idx].copy()
    if noise:
        u=rng.random(len(idx))<.32
        z=np.roll(idx,rng.integers(1,len(idx)))
        base[u]=b['base'][z[u]];prior[u]=b['scores'][z[u]]
        z=rng.random(len(idx))<.22
        eye[z]=np.roll(eye,1,axis=0)[z]
    x=pack_input(hist,w,goal,base,prior,prev,eye)
    return np.c_[x,kind,target,wgt].astype('f')
def population(b,key,seed):
    assert len(b['landmarks'])==50
    rng=np.random.default_rng(seed)
    args=dict(clone=None,delay=(27.,25.,34.),center=(19.,21.,44.),nudge=(23.,24.,36.))[key]
    training=np.flatnonzero(b['valid'])
    rows=[]
    for rep in range(4):
        rows.append(assembly(b,training,real(b,rng,training,rep>0),rng,rep>0))
    sizes=dict(real=len(training),uses=4)
    if args is not None:
        mask=b['valid']&(b['phase']<=1)
        off=b['j']-b['landmarks'][b['ep'],3]
        a=np.flatnonzero(mask&(off>=-22)&(off<4))
        c=np.flatnonzero(b['valid']&(b['phase']==2)&(b['teacher'][:,2]>.8))
        z=np.flatnonzero(mask&(off>=-3)&(off<6))
        idx=rng.choice(a,18000);rows.append(assembly(b,idx,recover(b,rng,idx,args),rng,True))
        idx=rng.choice(z,10500);rows.append(assembly(b,idx,delayed(b,rng,idx,2.5),rng,True))
        idx=rng.choice(c,4800);rows.append(assembly(b,idx,depart(b,rng,idx),rng,True))
        sizes.update(recovery=18000,slow=10500,depart=4800)
    data=np.concatenate(rows)
    assert data.shape[1]==256 and np.isfinite(data).all()
    return data,sizes
def loss(model,b):
    x=b[:,:248];phase=b[:,248].long();goal=b[:,249:255];weight=b[:,255]
    acts,logits=model(x)
    ref=acts.gather(1,phase[:,None,None].expand(-1,1,6)).squeeze(1)
    combined,_,prob=decide(acts,logits)
    def reg(u):
        return F.smooth_l1_loss(u/model.scale,goal/model.scale,reduction='none',beta=.16).mean(1)
    d=reg(ref);all_heads=reg(combined)
    cl=F.cross_entropy(logits,phase,reduction='none')
    weights=weight/weight.mean()
    l=torch.stack([d,all_heads,cl],1)
    l=(l*weights[:,None]).mean(0)
    return l[0]+.6*l[1]+.5*l[2],l
