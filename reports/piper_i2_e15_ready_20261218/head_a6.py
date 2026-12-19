"""A6. Temporal uncertainty is present only in the training loss."""
from coupled import *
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
    confidence=torch.sigmoid((age-2.4)/.85)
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
