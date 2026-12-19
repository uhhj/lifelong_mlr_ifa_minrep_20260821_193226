from coupled import *
"""A7. Learn interactions of applied intent, actual gap and motion cues."""
from coupled import Joint as Base
class Joint(Base):
    def __init__(self,ctx,variant):
        super().__init__(ctx,variant)
        self.importance.copy_(self.importance.new_tensor([4.,3.,1.3,2.8,1.5,2.,1.3,5.,3.6,3.,2.5,2.,1.1]))
        self.cross=nn.Sequential(nn.Linear(3*11,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.condition[0]=nn.Linear(96+25+32,96)
        self.cuda()
    def encode(self,x,w):
        raw=super().encode(x,w)
        kin=x[...,271:281]
        return torch.cat([raw[...,:96],kin,raw[...,106:]],-1)
    def output(self,z,pr,c):
        cmd=self.bins[pr.long()]
        motion=z[...,96:106]
        cues=torch.cat([motion[...,:7],torch.stack([c[...,k]for k in (5,8,9,24)],-1)],-1)
        joint=(cmd.unsqueeze(-1)*cues.unsqueeze(-2)).flatten(-2)
        return super().output(z,pr,torch.cat([c,self.cross(joint)],-1))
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
    logp=logits.log_softmax(-1)
    native=-logp.gather(2,cls.unsqueeze(2)).squeeze(-1)
    stable=-logp[...,1]
    # A short uncertain transition is permitted to stay at the previous target
    # in the loss. The model receives no reference edge time or duration cutoff.
    age=edge.float()
    confidence=torch.sigmoid((age-torch.where(opened,2.55,1.95))/.83)
    ambiguity=event.float()*(1.-confidence)
    c=native*(1-ambiguity)+stable*ambiguity
    p=logp.exp()
    prob=torch.where(opened,1-p[:,:,0],p[:,:,2])
    truth=want.float()*(1-ambiguity)+opened.float()*ambiguity
    mismatch=(prob-truth).square()
    risk=m.importance[ph]
    primary=(risk*c*(1.+1.3*event)).sum()/risk.sum()+.7*mismatch.amax(-1).mean()
    equal=y[:,1:]==y[:,:-1]
    flip=prob[:,1:]*(1-prob[:,:-1])+prob[:,:-1]*(1-prob[:,1:])
    primary+=.8*(flip*equal*confidence[:,1:]).mean()
    soft=odds.sigmoid()
    ce=F.cross_entropy(phase.flatten(0,1),ph.flatten(),reduction='none').view_as(y)
    align=(risk*((prob-soft)**2+.15*ce*confidence)).sum()/risk.sum()
    paired=(soft[:4].detach()-soft[4:]).square().mean()
    aux=.95*align+.2*paired
    return primary+aux,torch.stack([primary,aux]).detach()
