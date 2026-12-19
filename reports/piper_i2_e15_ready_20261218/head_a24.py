"""A24. Learn a continuous late-phase probability and push timing on frozen A22. No test or field inputs."""
from coupled import *
from head_a22 import Joint as Parent
class Joint(Parent):
    def __init__(self,ctx,variant):
        super().__init__(ctx,variant)
        assert sha(ROOT/'selection.json')=='e657f57423e7409d74a8cb8f3089d57125575f26de64b12c2a5e62b52feb5ce3'
        assert sha(ROOT/'head_a22.py')=='0209cd872df981ef56f3f50ca617622dc5b3844be62a3eb506a03d5919a7305a'
        assert sha(ROOT/'A22.pt')=='a74a1054a264af9f858ed9eda3b5609b62209cf2fb00550f3de636e993bf20ad'
        restore(self,load(ROOT/'A22.pt')['params'])
        self.requires_grad_(False)
        self.refine=nn.Sequential(nn.Linear(96+39+25,96),nn.LayerNorm(96),nn.SiLU(),
                       nn.Linear(96,48),nn.SiLU())
        self.subtask=nn.Linear(48,4)
        self.delta=nn.Linear(48,3)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.cuda()
    def assess(self,z,pr,c):
        raw,phase,odds=super().output(z,pr,c)
        h=self.refine(torch.cat([z[...,:135],c],-1))
        part=self.subtask(h)
        # The learned posterior is continuous. No cue disables a class.
        logit=self.delta(h)
        late=part.softmax(-1)[...,1:].sum(-1,keepdim=True)
        mixed=raw+late*logit
        return mixed,phase,odds,raw,part,logit
    def output(self,z,pr,c):return self.assess(z,pr,c)[:3]
def terms(m,fb,batch,edge,smoke=False):
    x,w,f,t,y,ph,start,inj,own=batch
    z=m.encode(x,w)
    args=(z.detach(),w,f,t,y,start,inj,own)
    ctx,pr=fb.sample(*args)
    if smoke:
        cc,v=fb.run(*args)
        assert torch.equal(v,pr)and torch.allclose(cc,ctx,atol=1e-6)
    logits,_,_,base,phase,shift=m.assess(z,pr,ctx)
    age=edge.float()
    desired=y==2
    opened=pr==2
    event=desired!=opened
    sep=(ph>=8)&(ph<12)
    push=ph==12
    part=torch.where(push,3,torch.where((ph==10)|(ph==11),2,torch.where(sep,1,0)))
    target=torch.where(event,torch.where(desired,2,0),1)
    logp=logits.log_softmax(-1)
    real=-logp.gather(-1,target.unsqueeze(-1)).squeeze(-1)
    hold=-logp[...,1]
    ambiguous=torch.sigmoid((1.90+1.0*push.float()-age)/.9)*event.float()
    boundary=(1-ambiguous)*real+ambiguous*hold
    focus=1.85*sep.float()+1.20*push.float()
    strong=focus*boundary*(1.+1.1*event.float())
    prob=logp.exp()
    open_p=torch.where(opened,1-prob[...,0],prob[...,2])
    label=(1.-ambiguous)*desired.float()+ambiguous*opened.float()
    worst=((open_p-label).square()*focus).amax(1)
    primary=strong.mean()+.3*worst.mean()
    # Distill earlier actions, learn to recognize late motion from observations.
    kl=(base.softmax(-1)*(base.log_softmax(-1)-logp)).sum(-1)
    ce=F.cross_entropy(phase.flatten(0,1),part.flatten(),reduction='none').view_as(y)
    aux=2.0*(kl*(ph<8)).mean()+.26*ce.mean()+.012*(shift.square().mean(-1)*(ph<8)).mean()+.002*shift.square().mean()
    return primary+aux,torch.stack([primary,aux]).detach()
