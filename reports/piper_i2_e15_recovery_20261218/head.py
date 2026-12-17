"""Causal decoder and validation metrics for the previous-target head."""
from recovery_inputs import *
class Recovery(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.body=nn.Sequential(nn.Dropout(.15),nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.25))
        self.cond=nn.Sequential(nn.Linear(195,64),nn.GELU(),nn.Linear(64,3))
        self.register_buffer('targets',torch.eye(3)*6)
    def forward(self,x,previous):
        return self.cond(torch.cat([self.body(x),self.targets[previous]],1))
def locked_head():
    path=ROOT/'recovery.pt'
    assert sha(path)==read(ROOT/'selection.json')['sha256']
    ck=load(path)
    assert ck['base']==PIN
    m=Recovery(len(ck['mu']))
    m.load_state_dict(ck['weights'],strict=True)
    return m.requires_grad_(False).cuda().eval(),ck['mu'].cuda(),ck['sd'].cuda()
@torch.no_grad()
def branches(head,x):
    # Parallel evaluation of every prior. Decode selects just one per step.
    model,mu,sd=head
    x=(x-mu)/sd
    probs=torch.stack([model(x,torch.full((len(x),),k,device=x.device)).softmax(1)for k in range(3)],1)
    assert torch.isfinite(probs).all()
    return probs.cpu().numpy()
def roll(p,d):
    # Score open/closed transitions on demos. Object identity for routing a
    # new close only is supplied by the demonstration, not as head input.
    out=np.full(len(p),-1)
    for k,e,_ in d['es']:
        prior=2
        mid=(e[1]+e[2])/2;end=(e[3]+e[4])/2
        for n in k:
            a=p[n,prior]
            if a==0 and prior==2:prior=int(mid<=d['j'][n]<end)
            elif a==2:prior=2
            out[n]=prior
    assert (out>=0).all()
    return out
def evaluate_head(prob,d,stale_ids,frozen):
    p=prob.argmax(2)
    out=roll(p,d)
    scores={k:[] for k in ['handle','cube','hold','release','post','approach','recovery']}
    def add(k,x):scores[k].append(float(x))
    hits=actual=expected=0
    for k,e,_ in d['es']:
        ok=d['ok'][k]
        r=d['j'][k];a=out[k]
        op=a==2
        changes=np.flatnonzero((op!=np.r_[True,op[:-1]])&ok)
        used=set()
        for h,t in enumerate(e):
            pool=[u for u in changes if u not in used and op[u]==bool(h%2) and abs(r[u]-t)<=6]
            if pool:used.add(min(pool,key=lambda u:abs(r[u]-t)))
        hits+=len(used);actual+=len(changes);expected+=len(e)
        for h,tag in [(0,'handle'),(2,'cube')]:
            c,j,b=e[h:h+3];obj=h//2
            prior=ok&(r>=c-30)&(r<c)
            late=ok&(r>=c)&(r<c+12)
            carrying=ok&(r>=c+12)&(r<j)
            after=ok&(r>=j+12)&(r<min(b-6,j+45))
            add('approach',op[prior].all() and prior.any())
            got=bool(np.any(a[late]==obj))
            add(tag,got)
            held=got and carrying.any() and (a[carrying]==obj).all()
            add('hold',held)
            release=held and np.any(op[ok&(r>=j)&(r<j+12)])
            add('release',release)
            add('post',release and after.any() and op[after].all())
    # Force the previous target to remain wrong at the switch and after a
    # delay, with width held at the pre-switch value. Allow 6 raw frames.
    f=frozen.argmax(2)
    group=d['ref'][stale_ids];dt=d['dt'][stale_ids]
    for t in np.unique(group):
        for lag in [0,6]:
            x=np.flatnonzero((group==t)&(dt>=lag)&(dt<lag+6)&d['ok'][stale_ids])
            if len(x):
                i=stale_ids[x[0]]
                add('recovery',np.any(f[x,d['prior'][i]]==(2 if d['goal'][i]==2 else 0)))
    val={k:float(np.mean(a))for k,a in scores.items()}
    val['event_f1']=2*hits/(actual+expected)
    val['score']=sum(val.values())/8
    val.update(hits=hits,actual=actual,expected=expected,
        accuracy=float(np.mean(out[d['ok']]==d['goal'][d['ok']])),
        counts={k:[int(sum(a)),len(a)]for k,a in scores.items()})
    return val
