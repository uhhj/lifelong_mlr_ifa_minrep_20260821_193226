"""A14. Soft evidence from positions and approach motion. All class logits stay finite."""
from coupled import *
from coupled import Joint as Base
class Joint(Base):
    def __init__(self,ctx,variant):
        super().__init__(ctx,variant)
        self.importance.copy_(self.importance.new_tensor([4.5,3.6,1.4,5.5,1.5,2.,1.5,4.7,3.6,3.,2.5,2.,1.1]))
        self.auxdyn=nn.Sequential(nn.Linear(25+33+6,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),
                                  nn.SiLU(),nn.Linear(64,13))
        path=ROOT/'moments.pt'
        assert sha(path)=='d78fff10df933920c8ea3890c637977b8ab37bb48ad74f1dc7dd43f3fbe3d76d'
        landmarks=load(path)
        self.center=nn.Parameter(landmarks['center'][::2].clone())
        self.logscale=nn.Parameter(landmarks['scale'][::2].log())
        self.close_offset=nn.Parameter(torch.full((3,),.65))
        self.risk=nn.Parameter(torch.ones(3))
        self.cuda()
    def encode(self,x,w):
        native=super().encode(x,w)
        k=x[...,271:304]
        q=x[...,-7:-1]
        dyn=torch.cat([k,q],-1)
        if self.training:
            dyn=dyn+.03*torch.randn_like(dyn)
        return torch.cat([native[...,:96],dyn,native[...,135:]],-1)
    def read(self,z,pr,c):
        h=self.condition(torch.cat([z[...,:96],c],-1))
        geom=self.auxdyn(torch.cat([z[...,96:135],c],-1))
        visible=self.objective(h)
        stages=.5*visible+.5*geom
        a=torch.logsumexp(stages.index_select(-1,self.close_id),-1)
        b=torch.logsumexp(stages.index_select(-1,self.open_id),-1)
        keep=torch.where(pr==2,b,a)
        belief=torch.stack([a,keep,b],-1)
        delta=(z[...,96:102].unsqueeze(-2)-self.center)/self.logscale.exp()
        distance=delta[...,:3].square().mean(-1)+.28*delta[...,3:].square().mean(-1)
        prior=self.close_offset-self.risk*torch.log1p(distance)*1.8
        close=torch.logsumexp(prior,-1)
        logits=self.event(h)+belief+torch.stack([close,close*0.,close*0.],-1)
        return logits,stages,b-a,geom,visible
    def output(self,z,pr,c):return self.read(z,pr,c)[:3]
def terms(m,fb,batch,edge,smoke=False):
    x,w,f,t,y,ph,start,inj,own=batch
    z=m.encode(x,w)
    args=(z.detach(),w,f,t,y,start,inj,own)
    ctx,pr=fb.sample(*args)
    if smoke:
        cc,v=fb.run(*args)
        assert torch.equal(v,pr)and torch.allclose(cc,ctx,atol=1.e-6)
    logits,phase,odds,geom,visible=m.read(z,pr,ctx)
    opened=pr==2;want=y==2
    event=opened!=want
    cls=torch.where(event,torch.where(want,2,0),1)
    logp=logits.log_softmax(-1)
    native=-logp.gather(2,cls.unsqueeze(2)).squeeze(-1)
    stable=-logp[...,1]
    # A short uncertain transition is permitted to stay at the previous target
    # in the loss. The model receives no reference edge time or duration cutoff.
    age=edge.float()
    center=1.65+2.55*(ph==4).float()+1.7*(ph==2).float()+.8*(ph==8).float()
    confidence=torch.sigmoid((age-center)/.85)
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
    for raw in [geom,visible]:
        part=F.cross_entropy(raw.flatten(0,1),ph.flatten(),reduction='none').view_as(y)
        aux+=.18*(risk*part*confidence).sum()/risk.sum()
    return primary+aux,torch.stack([primary,aux]).detach()
