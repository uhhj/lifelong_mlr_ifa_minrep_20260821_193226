"""Learned additive CLOSE corrections. Read only cues and history already in A23."""
from contact_head import *
from jaw_replay import Replay,go,arr,advance,apply
def history(s):
    return torch.stack([s[...,1],(2-s[...,0])*.5,s[...,-8:].mean(-1),s[...,4:].mean(-1)],-1)
def correction(coeff,s):
    return coeff[...,0]+(coeff[...,1:]*history(s)).sum(-1)
class ContextReplay(Replay):
    def decide(self,row,state):
        t=row[:,-3];overwrite=row[:,-1]
        _,route,raw=self.teacher(row[:,:4158],row[:,4158:4307],t,state)
        delta=correction(row[:,4307:4312],state)
        decision=torch.stack([raw[:,0]+delta,raw[:,1],raw[:,2]],1)
        cmd=apply(decision.argmax(1),state[:,0],route)
        current=torch.where(overwrite>=0,overwrite,cmd)
        return advance(state,current,t,row[:,4157]*1.e3),route,raw
    def walk(self,x,stage,t,inc=None,initial=None,force=None):
        if inc is None or inc.ndim==2:
            # Parity replay against A23 before the residual is applied.
            inc=x.new_zeros((*x.shape[:2],5))
        f=torch.cat([stage,inc],-1)
        return super().walk(x,f,t,None,initial,force)
class OffsetHead(Contact):
    def __init__(self,dim):
        super().__init__(dim)
        self.register_buffer('loc',torch.zeros(1,3))
        self.register_buffer('radius',torch.ones(1,3))
        self.position=nn.Sequential(nn.Linear(18,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(168,112),nn.SiLU(),nn.Linear(112,48),nn.SiLU(),nn.Linear(48,5))
        self.direct=nn.Linear(18,5)
        for z in [self.mix[-1],self.direct]:
            nn.init.zeros_(z.bias);nn.init.zeros_(z.weight)
    def reference(self,x):
        # Centers and scales learned only on the 50 training demonstrations.
        with torch.no_grad():
            self.loc.copy_(x[:,:3].mean(0))
            self.radius.copy_(x[:,:3].std(0))
    def forward(self,x):
        a=3.*torch.tanh((x-self.mu)/(3.*self.scale))
        q=self.geometry(a[:,:43])
        delta=(x[:,:3]-self.loc)/self.radius
        d=4.*torch.tanh(delta/4.)
        z=torch.cat([d,d.square()/4.,d.tanh(),torch.exp(-.5*d.square()),
                     torch.exp(-.125*d.square()),a[:,3:6]],1)
        loc=self.position(z)
        image=self.sight(a[:,43:1579].reshape(-1,4,16,24))
        vis=torch.cat([image,self.semantic(a[:,1579:])],1)
        coeff=self.mix(torch.cat([q,vis,loc],1))+self.direct(z)
        return coeff,self.aux(vis)
def weight():
    pick=read(D/'refit_pick.json')['pick']
    path=D/(pick['tag']+'_best.pt')
    assert sha(path)==pick['sha']
    p=load(path)
    assert p['parent']==sha(A23) and p['steps']==pick['step']
    m=OffsetHead(p['dim'])
    m.load_state_dict(p['params'],strict=True)
    return m.cuda().requires_grad_(False).eval()
