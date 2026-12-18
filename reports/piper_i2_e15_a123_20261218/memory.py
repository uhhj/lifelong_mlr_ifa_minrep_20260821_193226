"""I2 jaw heads only. E15 and the M3 stage estimator are immutable."""
from prepare import *
import copy
# State layout: previous applied target code, event flag, event time, event width, 48 close bits.
# 0,1,2 stand for 5,30,55 mm. Decision times are seconds, openings are mm.
def blank(n,device='cuda'):
    state=torch.zeros((n,52),device=device)
    state[:,0]=2
    return state

def advance(s,new,now,w):
    changed=new!=s[:,0]
    stored=torch.stack([new,torch.where(changed,1.,s[:,1]),
            torch.where(changed,now,s[:,2]),torch.where(changed,w,s[:,3])],1)
    return torch.cat([stored,s[:,5:],(new!=2).float()[:,None]],1)

def apply(label,prev,stage):
    # Same as split_goal(5, previous, stage, 30) on CLOSE.
    obj=((stage>=3)&(stage<=5)).float()
    return torch.where(label==2,2.,torch.where((label==0)&(prev==2),obj,prev))

def observations(x):
    # Last actual gap and motion over the last three and seven observed steps, all in mm.
    return x[...,[ -1,-22,-50]]*1000

class Jaw(nn.Module):
    def __init__(self,name,ctx):
        super().__init__()
        assert name in ['A0','A1','A2','A3']
        self.name=name
        net,mu,sd=ch.selected() if name=='A0'else ch.locked_head()
        self.core=copy.deepcopy(net).requires_grad_(name!='A0')
        self.register_buffer('mu',mu)
        self.register_buffer('sd',sd)
        m=ctx[2]
        self.stage_model=copy.deepcopy(m.head).requires_grad_(False).eval()
        self.register_buffer('hscale',torch.tensor(2/m.norm['scale'][21:25],dtype=torch.float32))
        self.register_buffer('bins',torch.eye(3))
        if name!='A0':
            # Additional inputs all start with zero contribution to the inherited logits.
            self.event=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,32),nn.Tanh())
            self.adjust=nn.Linear(32,64,bias=False)
            nn.init.zeros_(self.adjust.weight)
            self.cue=nn.Linear(32,3,bias=False)
            nn.init.zeros_(self.cue.weight)
        if name=='A3':
            self.gru=nn.GRU(195,64,batch_first=True)
            self.aux=nn.Linear(64,10)
            self.memory=nn.Linear(64,64,bias=False)
            nn.init.zeros_(self.memory.weight)
        self.cuda()
    def train(self,mode=True):
        super().train(mode)
        self.stage_model.eval()
        if self.name=='A0':self.core.eval()
        return self
    def gru_forward(self,inp,hidden=None):
        # Keep recurrent state transfer in full precision, independent of chunk length.
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            return self.gru(inp,hidden)
    def encode(self,x,w):
        # Independent, causal sequences. The recurrent head never sees future frames.
        z=self.core.body((x-self.mu)/self.sd)
        if self.name=='A3':
            inp=torch.cat([z,(w-30)/20],-1)
            h,_=self.gru_forward(inp)
            return torch.cat([z,h],-1)
        return z
    def phase(self,feat,s):
        hist=torch.stack([s[:,-1],s[:,-8:].mean(1),s[:,-24:].mean(1),s[:,-48:].mean(1)],1)
        phase=feat.clone()
        phase[:,21:25]+=hist*self.hscale
        return self.stage_model(phase)[:,8:17].softmax(-1)
    def context(self,s,t,width,prob):
        prev=s[:,0]
        has=s[:,1]
        elapsed=(t-s[:,2])*has
        w=width[:,0]
        # No timing condition on the action. These are continuous learned inputs.
        event=torch.stack([has*(prev==2),has*(prev!=2),has*torch.log1p(elapsed*3),
              has*torch.exp(-elapsed*4),has*torch.exp(-elapsed),
              (w-30)/20,has*(s[:,3]-30)/20,has*(w-s[:,3])/20,
              (w-width[:,1])/12,(w-width[:,2])/20],1)
        return torch.cat([self.bins[prev.long()],event,prob],1)
    def logits(self,z,prev,c):
        h=torch.cat([z[...,:192],self.core.targets[prev.long()]],-1)
        if self.name=='A0':
            return self.core.cond(h)
        new=self.event(c)
        a=self.core.cond[0](h)+self.adjust(new)
        if self.name=='A3':a=a+self.memory(z[...,192:])
        return self.core.cond[2](self.core.cond[1](a))+self.cue(new)
    def step(self,z,w,stage,now,s,route):
        # route=-1 uses the model's past targets. A nonnegative value is the
        # established archived routing stage, for a separate matched-control replay.
        p=self.phase(stage,s)
        c=self.context(s,now,w,p)
        raw=self.logits(z,s[:,0],c)
        obj=torch.where(route>=0,route,p.argmax(-1))
        return apply(raw.argmax(-1),s[:,0],obj),c,p.argmax(-1)

class ClipIndex:
    """The same 8 x 32 training windows per step for every group."""
    def __init__(self,data,d):
        from train_chain import mine
        x=data['x'][0]
        prob=branches(ch.locked_head(),x.cuda())
        _,hard,counts=mine(d,prob)
        c=train_clips(d)
        pos=d['j'][c]
        edge=d['goal'][c]!=d['last'][c]
        opening=d['goal'][c]==2
        middle=(np.arange(32)>=5)&(np.arange(32)<18)
        start=np.flatnonzero((edge&(~opening)&middle).any(1))
        release=np.flatnonzero((edge&opening&middle).any(1))
        tricky=np.flatnonzero(hard[c[:,5:22]].any(1))
        rng=np.random.default_rng(1816)
        steps=30*81
        pick=np.stack([rng.integers(len(c),size=steps),
              rng.choice(tricky,steps),rng.choice(start,steps),rng.choice(release,steps)],1)
        self.I=np.concatenate([c[pick],c[pick]],axis=1).copy()
        assert self.I.shape==(steps,8,32) and d['ok'][self.I].all()
        assert (np.diff(d['j'][self.I],axis=-1)==1).all()
        # Normal batches plus counterfactual pairs. Features for the latter
        # include frozen feedback and 350/700 ms extra opening lag.
        mode=np.zeros((steps,8),int)
        mode[:,4]=rng.choice([2,3],steps)
        mode[:,5]=0
        mode[:,6]=rng.choice([0,1],steps)
        mode[:,7]=rng.choice([1,2,3],steps)
        self.mode=mode
        injection=np.full_like(self.I,-1)
        for b in [6,7]:
            rows=self.I[:,b]
            active=(d['goal'][rows]!=d['last'][rows])&middle&((d['goal'][rows]==2)==(b==7))
            assert active.any(1).all()
            ix=active.argmax(1)
            lengths=rng.integers(1,8,size=steps)
            delta=np.arange(32)[None,:]-ix[:,None]
            # Suppress a switch as if a command were missed. No state reset.
            injection[:,b][(delta>=0)&(delta<lengths[:,None])]=-2
        # A single wrong previous command, away from the desired switching boundary.
        ix=np.array([rng.choice(np.flatnonzero(hard[z[5:22]]))+5 for z in self.I[:,5]])
        rows=self.I[np.arange(steps),5,ix]
        assert (d['goal'][rows]==2).all()
        wrong=np.where(d['prior'][rows]==1,1,0)
        injection[np.arange(steps),5,ix]=wrong
        self.inj=injection
        prob=np.minimum(1.,(np.arange(steps)//81+1)/15.)[:,None]
        self.own=(rng.random((steps,8))<prob)
        self.note=dict(seed=1816,epochs=30,steps=81,clips_per_step=8,length=32,
            total=steps*256,n_clips=len(c),pool=[len(c),len(tricky),len(start),len(release)],
            mined=counts,unique_windows=int(len(np.unique(self.I))),
            index_sha=digest(self.I),variant_sha=digest(mode),injection_sha=digest(injection),
            schedule_sha=digest(self.own),variants=np.bincount(mode.ravel(),minlength=4).tolist(),
            missed=int((injection==-2).sum()),false_close=int((injection>=0).sum()),
            recursive=int(self.own.sum()),num_clips=int(self.own.size))
        self.I=torch.as_tensor(self.I,device='cuda')
        self.mode=torch.as_tensor(mode,device='cuda')
        self.inj=torch.as_tensor(injection,device='cuda')
        self.own=torch.as_tensor(self.own,device='cuda')
    def batch(self,b,data,starts,recursive):
        idx=self.I[b]
        mode=self.mode[b]
        x=data['x'][mode[:,None],idx]
        return (x,observations(x),data['stage'][mode[:,None],idx],data['times'][idx],
            data['target'][idx],data['aux'][idx],starts[mode,idx[:,0]],self.inj[b],
            self.own[b] if recursive else torch.zeros_like(self.own[b]))

def teacher_start(data,d):
    # True history ends strictly before each training clip. The sampled
    # clip itself follows teacher or predicted actions per the ablation.
    w=data['x'][:,:,-1].cpu().numpy()*1000
    t=data['times'].cpu().numpy()
    g=d['goal']
    result=np.zeros((*w.shape,52),np.float32)
    for k,_,_ in d['es']:
        a=np.zeros((len(w),52),'f')
        a[:,0]=2
        for i in k:
            result[:,i]=a
            if a[0,0]!=g[i]:
                a[:,1]=1
                a[:,2]=t[i]
                a[:,3]=w[:,i]
            a[:,0]=g[i]
            a[:,4:-1]=a[:,5:].copy()
            a[:,-1]=g[i]!=2
    assert np.array_equal(result[0,:,0],d['last'])
    return torch.as_tensor(result,device='cuda')

def split_data(sp):
    manifest=read(ROOT/'test_cache.json') if sp=='test' else read(ROOT/'prepared.json')[sp]
    path=ROOT/(sp+'.pt')
    assert sha(path)==manifest['private_hash']
    d=details(sp)
    batch={k:v.cuda()for k,v in load(path).items()}
    assert np.array_equal(batch['valid'].cpu().numpy(),d['ok'])
    assert np.array_equal(batch['target'].cpu().numpy(),d['goal'])
    assert torch.isfinite(batch['x']).all() and torch.isfinite(batch['stage']).all()
    return batch,d
