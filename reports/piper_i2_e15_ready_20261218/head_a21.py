"""A21. Estimate closure with deceleration, displacement and pose over the actual eight observations."""
from head_a10 import Joint as Parent
from coupled import *
class Joint(Parent):
    def __init__(self,ctx,variant):
        super().__init__(ctx,variant)
        assert sha(ROOT/'head_a10.py')=='39e7f7a3b7a20247382d02506b82c49ec3e0b23040b018b6a5858ae237983e34'
        assert sha(ROOT/'A10.pt')=='f76d30d280d0b857f84ad2d3864e023d34538340116bfcfd60f7eaa2c31aa42c'
        assert sha(ROOT/'moments.pt')=='d78fff10df933920c8ea3890c637977b8ab37bb48ad74f1dc7dd43f3fbe3d76d'
        restore(self,load(ROOT/'A10.pt')['params'])
        self.requires_grad_(False)
        m=load(ROOT/'moments.pt')
        self.register_buffer('means',m['center'][::2].clone())
        self.register_buffer('scales',m['scale'][::2].clone())
        self.proposal=nn.Sequential(nn.Linear(34+18+6+7,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,3))
        nn.init.zeros_(self.proposal[-1].weight)
        nn.init.zeros_(self.proposal[-1].bias)
        self.penalty=nn.Parameter(torch.full((3,),.75))
        self.softness=nn.Parameter(torch.tensor(.75))
        self.cuda()
        self.train()
    def train(self,mode=True):
        super().train(False)
        self.proposal.train(mode)
        return self
    def estimate(self,z,pr,c):
        native,stages,odds,*_=super().read(z,pr,c)
        x=z[...,96:135]
        delta=(x[...,:6].unsqueeze(-2)-self.means)/self.scales
        d=delta[...,:3].square().mean(-1)+.25*delta[...,3:].square().mean(-1)
        cues=delta.tanh().flatten(-2)
        speed=delta[...,3:].square().mean(-1)
        pose=delta[...,:3].square().mean(-1)
        first=x[...,15:21]*.12
        middle=x[...,21:27]*.05
        last=x[...,27:33]*.02
        slow=(middle-last).norm(dim=-1)/2.
        prev=(first-middle).norm(dim=-1)/4.
        now=last.norm(dim=-1)
        a=(middle/3.-(first-middle)/4.).norm(dim=-1)
        b=(last-(middle-last)/2.).norm(dim=-1)
        motion=torch.stack([prev,slow,now,slow-prev,now-prev,a,b],-1)*65.
        scores=self.proposal(torch.cat([x[...,:10],x[...,15:],cues,torch.exp(-speed),torch.exp(-pose),motion],-1))
        spatial=scores-self.penalty*d
        shift=torch.logsumexp(spatial,-1)
        # This parameterization leaves the entire release head unchanged.
        odds0=native[...,0]-torch.logsumexp(native[...,1:],-1)
        step=(shift-self.softness*odds0)*self.bins[pr.long()][...,2]
        adjusted=native+torch.stack([step,0.*step,0.*step],-1)
        return adjusted,stages,odds,scores,shift,native
    def output(self,z,pr,c):return self.estimate(z,pr,c)[:3]
def terms(m,fb,batch,edge,smoke=False):
    x,w,f,t,y,ph,start,inj,own=batch
    z=m.encode(x,w)
    args=(z.detach(),w,f,t,y,start,inj,own)
    ctx,pr=fb.sample(*args)
    if smoke:
        cc,v=fb.run(*args)
        assert torch.equal(v,pr) and torch.allclose(cc,ctx,atol=1.e-6)
    logits,_,_,scores,shift,prior=m.estimate(z,pr,ctx)
    if smoke:
        assert torch.equal(logits[pr!=2],prior[pr!=2])
    prob=logits.softmax(-1)[...,0]
    age=edge.float()
    positive=y!=2
    target=positive*torch.sigmoid((age-(1.6+(ph==2)*1.25))/.80)
    ready=pr==2
    weight=ready*(1.+positive*1.1+1.6*(ph==0)+.65*(ph==1))
    odds=logits[...,0]-torch.logsumexp(logits[...,1:],-1)
    ce=F.binary_cross_entropy_with_logits(odds,target,reduction='none')
    primary=(weight*ce).mean()+.20*((prob-target).abs()*ready).amax(1).mean()
    prior_weight=torch.exp(-.65*shift.abs().detach())
    supervise=(ready | (positive&(age<=12))).float()
    fit=F.binary_cross_entropy_with_logits(shift,target,reduction='none')
    aux=.7*(fit*supervise).mean()+.0007*(scores.square()).mean()+.003*(shift.square()*prior_weight).mean()
    return primary+aux,torch.stack([primary,aux]).detach()
