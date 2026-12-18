"""A2 E23 continuation. Joint visual, jaw and tool motion readout only."""
from transition_data import *
import time
FILES=['transition_data.py','refine.py','fit_a4.py','prepared.json']
COST=[3.5,2.2,1.3,2.,1.6,1.,1.3,2.,4.,3.5,2.5,2.,1.25]
def config():
    c=ft.configuration()
    return dict(parent=PARENT,epoch=23,base=PIN,seed=c['seed'],epochs=30,steps=81,batch=256,clip=32,clips=8,
        targets=c['targets'],lag_ms=c['lag_ms'],selection=c['selection'],tie=c['tie'],route=c['route'],
        jaw_lr=4.e-5,context_lr=1.e-4,fusion_lr=8.e-4,cosine_end=3.e-6,weight_decay=.01,
        phases=PHASES,weights=COST,edge_extra=2.25,peak=.65,flip=.75,stage_ce=.28,
        open_ce=.16,paired=.10,mode='A2 sequence index and applied intent histories')
def codehash():
    return {k:sha(D/k)for k in FILES}
class A4(old.Jaw):
    def __init__(self,ctx):
        super().__init__('A2',ctx)
        self.name='A4'
        base=load(BASE/'A2.pt')
        assert base['base']==PIN and base['epoch']==23 and base['name']=='A2'
        restore(self,base['params'])
        self.wrist=nn.Sequential(nn.Conv2d(4,16,3,padding=1,stride=2),
            nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,24,3,padding=1,stride=2),
            nn.GroupNorm(4,24),nn.SiLU(),nn.Flatten(),nn.Linear(24*4*6,64),
            nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.10))
        self.motion=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,64),nn.LayerNorm(64),nn.SiLU())
        self.fusion=nn.Sequential(nn.Linear(192,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Dropout(.12),nn.Linear(96,64),nn.SiLU())
        self.substage=nn.Linear(64,len(PHASES))
        self.opening=nn.Linear(64,2)
        self.delta=nn.Linear(64,192,bias=False)
        nn.init.zeros_(self.delta.weight)
        self.register_buffer('costs',torch.tensor(COST,dtype=torch.float32))
        self.cuda()

    def augmented(self,x,w):
        # The assigned label, episode timing and ground-truth stage are never inputs.
        view=x[...,:CUES].reshape(-1,4,16,24)
        dyn=x[...,CUES:CUES+6]
        native=x[...,CUES+6:]
        core=self.core.body((native-self.mu)/self.sd)
        extra=torch.stack([(w[...,0]-w[...,1])/12,(w[...,0]-w[...,2])/18,
                           dyn[...,3:6].norm(dim=-1)],dim=-1)
        kin=self.motion(torch.cat([dyn,(w-35.)/25.,extra],dim=-1))
        eye=self.wrist(view).reshape_as(kin)
        joint=self.fusion(torch.cat([eye,kin,eye*kin],dim=-1))
        return core+self.delta(joint),joint

    def encode(self,x,w):
        return self.augmented(x,w)[0]

def loss(m,fb,batch,smoke=False):
    x,w,f,t,y,phase,s,inj,own=batch
    z,feature=m.augmented(x,w)
    args=(z.detach(),w,f,t,y,s,inj,own)
    ctx,prior=fb.sample(*args)
    if smoke:
        a,b=fb.run(*args)
        assert torch.equal(b,prior)and torch.allclose(a,ctx,atol=1e-6)
        assert torch.equal(prior[:,0],s[:,0])
        assert torch.equal(y[:4],y[4:]) and torch.equal(phase[:4],phase[4:])
    logits=m.logits(z,prior,ctx)
    was=(prior==2);want=y==2
    label=torch.where(was==want,1,torch.where(want,2,0))
    event=was!=want
    ce=F.cross_entropy(logits.flatten(0,1),label.flatten(),reduction='none').view_as(y)
    p=logits.softmax(-1)
    opened=torch.where(was,1-p[:,:,0],p[:,:,2])
    fail=torch.where(want,1-opened,opened)
    same=y[:,1:]==y[:,:-1]
    flip=opened[:,1:]*(1-opened[:,:-1])+opened[:,:-1]*(1-opened[:,1:])
    # The relative event emphasis follows A2. Increase supervised loss on approach,
    # loaded carry, pending release, separation and withdrawal, without resampling.
    weight=m.costs[phase]
    main=(ce*weight*(1.+2.25*event.float())).sum()/weight.sum()
    main=main+.65*fail.amax(1).mean()+.75*(flip*same*(1+2*event[:,:-1].float())).mean()
    stage=m.substage(feature)
    soft_stage=F.cross_entropy(stage.flatten(0,1),phase.flatten(),reduction='none').view_as(y)
    direction=m.opening(feature)
    open_loss=F.cross_entropy(direction.flatten(0,1),want.long().flatten(),reduction='none').view_as(y)
    # Identical wrist views and tool motion with real vs. delayed/frozen feedback.
    pair=F.kl_div(F.log_softmax(stage[4:],-1),stage[:4].detach().softmax(-1),reduction='none').sum(-1)
    aux=((.28*soft_stage+.16*open_loss)*weight).sum()/weight.sum()+.10*pair.mean()
    return main+aux,torch.stack([main,aux]).detach()

def optimizer(m):
    params=[(k,v)for k,v in m.named_parameters()if v.requires_grad]
    def group(k):
        if k.startswith('core.'):return 0
        if k.startswith(('event.','adjust.','cue.')):return 1
        return 2
    groups=[[p for k,p in params if group(k)==i]for i in range(3)]
    assert all(groups)and sum(p.numel()for g in groups for p in g)==trainables(m)
    assert not any(p.requires_grad for p in m.stage_model.parameters())
    c=config()
    o=torch.optim.AdamW([dict(params=g,lr=c[k])for g,k in zip(groups,['jaw_lr','context_lr','fusion_lr'])],
                        weight_decay=c['weight_decay'],fused=True)
    return o,torch.optim.lr_scheduler.CosineAnnealingLR(o,2430,eta_min=c['cosine_end'])

def data_for_training():
    batch,d=split('train')
    index=old.ClipIndex(dict(x=batch['x'][...,-2616:]),d)
    assert index.note==read(BASE/'smoke.json')['sampler']
    assert torch.equal(index.I[:,:4],index.I[:,4:])
    start=teacher_start(batch,d)
    val,vd=split('val')
    ev=DemoEval(val,vd)
    return batch,index,start,ev
def create(ctx):
    seed()
    m=A4(ctx)
    return m
def baseline(ctx):return ft.selected_model('A2',ctx)
def reload(ctx):
    row=read(D/'A4.json')
    path=D/'A4.pt'
    assert sha(path)==row['weight_hash']
    w=load(path)
    assert w['parent']==PARENT and w['base']==PIN and w['epoch']==row['best']['epoch']and w['name']=='A4'
    m=create(ctx)
    restore(m,w['params'])
    return m.eval()
def check_lock():
    lock=read(D/'lock.json')
    assert lock['parent']==PARENT and lock['base']==PIN
    assert lock['inputs']==codehash()
    for name,h in lock['files'].items():assert sha(D/name)==h
    return sha(D/'lock.json')
