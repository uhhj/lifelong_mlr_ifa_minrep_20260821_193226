"""Joint phase and action learning with an unrestricted three-class readout."""
from frozen_source import *
import copy
def regularize(x,rate,training):
    if not training or rate<=0:return x
    # A feature family is perturbed consistently across each contiguous clip.
    return x*F.dropout(torch.ones_like(x[...,:1,:1]),p=rate)
class Joint(nn.Module):
    def __init__(self,ctx,variant):
        super().__init__()
        self.name=variant
        self.stage_model=copy.deepcopy(ctx[2].head).requires_grad_(False).eval()
        self.register_buffer('hscale',torch.tensor(2/ctx[2].norm['scale'][21:25],dtype=torch.float32))
        self.register_buffer('bins',torch.eye(3))
        self.register_buffer('open_id',torch.tensor([0,1,4,5,8,9,10,11]))
        self.register_buffer('close_id',torch.tensor([2,3,6,7,12]))
        self.register_buffer('importance',torch.tensor([3.,3.,1.3,2.3,1.4,1.7,1.3,2.4,3.6,3.,2.5,2.,1.1]))
        self.body=nn.Sequential(nn.LayerNorm(192),nn.Dropout(.24),nn.Linear(192,48),nn.SiLU())
        self.hand=nn.Sequential(nn.LayerNorm(64),nn.Dropout(.12),nn.Linear(64,40),nn.SiLU())
        self.motion=nn.Sequential(nn.Linear(33,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.observer=nn.Sequential(nn.Linear(48+40+32+15,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.condition=nn.Sequential(nn.Linear(96+25,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.objective=nn.Linear(64,13)
        self.event=nn.Linear(64,3)
        self.cuda()

    def train(self,mode=True):
        super().train(mode)
        self.stage_model.eval()
        return self

    def encode(self,x,w):
        # Frozen E15-A4 visual representation and auxiliary outputs, plus FK
        # velocity, recent joint motion and jaw feedback. All are causal.
        native=self.body(x[...,:192])
        local=self.hand(x[...,192:256])
        p=x[...,256:271]
        kin=x[...,271:304]
        if self.training:
            native=regularize(native,.30,True)
            local=regularize(local,.10,True)
            p=regularize(p,.20,True)
            kin=kin+.045*torch.randn_like(kin)
        h=self.observer(torch.cat([native,local,self.motion(kin),p],-1))
        return torch.cat([h,torch.zeros_like(h)],-1)

    phase=old.Jaw.phase
    def context(self,s,t,w,p):
        z=old.Jaw.context(self,s,t,w,p)
        hist=torch.stack([s[:,-n:].mean(1) for n in (8,24,48)],1)
        return torch.cat([z,hist],-1)

    def output(self,z,pr,c):
        h=self.condition(torch.cat([z[...,:96],c],-1))
        stages=self.objective(h)
        # Compute a soft marginal over the independently labelled phases.
        # All three action logits are finite, and all decisions remain available.
        a=torch.logsumexp(stages.index_select(-1,self.close_id),-1)
        b=torch.logsumexp(stages.index_select(-1,self.open_id),-1)
        keep=torch.where(pr==2,b,a)
        belief=torch.stack([a,keep,b],-1)
        logits=self.event(h)+belief
        return logits,stages,b-a
    def logits(self,z,pr,c):return self.output(z,pr,c)[0]
    step=old.Jaw.step

def terms(m,fb,batch,edge,smoke=False):
    x,w,f,t,y,ph,start,inj,own=batch
    z=m.encode(x,w)
    args=(z.detach(),w,f,t,y,start,inj,own)
    ctx,pr=fb.sample(*args)
    if smoke:
        cc,v=fb.run(*args)
        assert torch.equal(v,pr)and torch.allclose(cc,ctx,atol=1.e-6)
    logits,phase,odds=m.output(z,pr,ctx)
    opened=pr==2;want=y==2
    event=opened!=want
    cls=torch.where(event,torch.where(want,2,0),1)
    def ce(logits,label):
        return F.cross_entropy(logits.flatten(0,1),label.flatten(),reduction='none').view_as(y)
    c=ce(logits,cls)
    p=logits.softmax(-1)
    prob=torch.where(opened,1-p[:,:,0],p[:,:,2])
    mismatch=torch.where(want,1-prob,prob)
    risk=m.importance[ph]
    # Score hold errors more strongly than a small, still timely difference
    # in a new transition. Targets and evaluation timestamps are never shifted.
    start_weight=.15+.85*(1.-torch.exp(-edge.float()/3.))
    penalty=risk*start_weight
    primary=(penalty*c*(1.+1.5*event)).sum()/risk.sum()
    primary+=.65*(mismatch*start_weight).amax(-1).mean()
    equal=y[:,1:]==y[:,:-1]
    flip=prob[:,1:]*(1-prob[:,:-1])+prob[:,:-1]*(1-prob[:,1:])
    primary+=.8*(flip*equal*start_weight[:,1:]).mean()
    soft=odds.sigmoid()
    # Require agreement on both the intended target and stage, not forced actions.
    align=(penalty*((prob-soft)**2+.15*ce(phase,ph))).sum()/risk.sum()
    paired=(soft[:4].detach()-soft[4:]).square().mean()
    aux=.9*align+.2*paired
    return primary+aux,torch.stack([primary,aux]).detach()
