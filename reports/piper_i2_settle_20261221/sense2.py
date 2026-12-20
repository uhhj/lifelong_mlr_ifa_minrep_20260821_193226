"""Learnable contact-state evidence and recovery history, supervised entirely on the original split.
The readout is continuous. No comparison to a fixed aperture or elapsed time in inference.
"""
from phase_run import *
from motor_fit import met
class Sense(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(8+4+4+4,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,3))
        self.history=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,w,prev,stage):
        d=w[:,-1:]-torch.cat([w[:,:1],w[:,4:7]],1)
        v=torch.cat([(w-11.)/8.,d/6.,(w[:,4:]-11.)/3.,prev[:,None],stage[:,None],
              (w[:,-1:]-11.)/2.,(w[:,-1:]-w[:,-2:-1])/2.],1)
        return self.f(torch.asinh(v))
    def track(self,last,prob,prev,stage):
        q=torch.stack([last,prob[:,1],prev,stage],1)
        return self.history(q).sigmoid().flatten()
def set_of(sp):
    b=frozen(sp);a=examples(sp)
    rng=np.random.default_rng({'train':791,'val':9971,'test':9967}[sp])
    valid=arr(b['valid']).astype(bool)
    hist=arr(b['x'][:,-56:]).reshape(-1,8,7)[:,:,6]*1.e3
    near=arr(a['near'])&valid&(arr(b['before'][:,0])==0.)
    block=arr(a['block_all'])
    u=rng.uniform
    signals=[]
    def add(w,prev,stage,y):
        n=len(w)
        signals.append(np.c_[w,np.broadcast_to(prev,n),np.broadcast_to(stage,n),np.broadcast_to(y,n)])
    # Contrast observed hold widths against missed grasps with several collapse profiles.
    v=valid&~near
    add(hist[v],arr(b['before'])[v,0]/2.,block[v],0)
    base=hist[near]
    seq=np.repeat(base,9,0)
    n=len(seq)
    grid=np.arange(8,dtype=float)[None,:]
    width=u(8.,18.,(n,1))
    high=u(13.,48.,(n,1))
    hold=width+(high-width)*np.clip((u(-4.,8.,(n,1))-grid)/u(.85,7.,(n,1)),0.,1.)
    hold+=rng.normal(0.,.11,hold.shape)
    add(hold,0.,0.,2)
    # Measured examples in this group include continued approach. Teach the original path for wide observations.
    add(base,0.,0.,np.where(base[:,-1]<17.,2,0))
    op=u(1.1,6.45,(n,1))
    prev=u(9.,35.,(n,1))
    slip=op+(prev-op)*np.clip((u(-5.,7.,(n,1))-grid)/u(.65,6.5,(n,1)),0.,1.)
    slip+=rng.normal(0.,.12,slip.shape)
    add(slip,0.,0.,1)
    add(slip,1.,0.,0)
    add(hold,1.,0.,0)
    add(slip,0.,1.,0)
    add(hold,0.,1.,0)
    add(u(0,70.,(n,8)),1.,1.,0)
    # Previous command is open: slow and fast rebounds from small gaps, including
    # situations where the instantaneous reading overlaps a stable loaded width.
    for speed in [.55,2.1,5.,9.]:
        low=u(.5,7.,(n,1))
        first=u(-5.,7.,(n,1))
        rate=u(.46,1.54,(n,1))*speed
        rising=low+np.maximum(grid-first,0.)*rate
        rising=np.minimum(55.,rising)+rng.normal(0.,.14,(n,8))
        src=seq.copy();src[:,-1]=low[:,0]
        for k in range(1,8):
            term=(first[:,0]>=k)&(rng.random(n)<.62)
            rising[term,:k]=src[term,:k]
        add(rising,1.,0.,0)
    # The nearest previous commands remain useful during the first partial rebound.
    from stress_seq import bank
    for alt in ([False,True]if sp=='train'else [False]):
        s=bank(sp,diverse=alt)
        wg=arr(s['d']['x'][:,-56:]).reshape(-1,8,7)[:,:,6]*1.e3
        ids=arr(s['d']['ep'])
        anchors=read(D/('anchors_'+sp+'_private.json'))
        rows=arr(b['j']);z=np.zeros(len(wg),bool);at=0
        for r in s['cases']:
            k=anchors[r['ep']];c=np.searchsorted(rows,k['c'])
            if k['clean'] and valid[r['start']]and np.all(valid[c-3:c+15]) and np.all(np.diff(rows[c-3:c+15])==1):
                z[at+1:at+r['end']]=True
            at+=r['n']
        add(wg[z],1.,0.,0)
    X=as_tensor(np.vstack(signals))
    return X[:,:8],X[:,8],X[:,9],X[:,10].long()
def train(smoke=False):
    seed(312,False);audit()
    m=Sense();a=set_of('train');b=set_of('val')
    N=12 if smoke else 1458
    opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.003)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.006,total_steps=N,pct_start=.12,final_div_factor=20.)
    weight=torch.zeros(len(a[-1]))
    for i,v in enumerate([.5,.25,.25]):
        j=a[-1]==i;weight[j]=v/j.sum()
    draws=torch.multinomial(weight,N*256,replacement=True).view(N,256)
    best=None
    for step,j in enumerate(draws,1):
        w,prev,stage,y=(u[j]for u in a)
        opt.zero_grad(set_to_none=True)
        z=m(w+.055*torch.randn_like(w),prev,stage)
        loss=F.cross_entropy(z,y,reduction='none')
        # Training histories include misses, continuing release, contact again and later object handling.
        last=torch.randint(0,2,(len(j),)).float()
        teacher=F.one_hot(y,3).float()
        norm=last*.94+.03*torch.rand_like(last)
        pred=m.track(norm*.99,teacher*.96+.025*torch.rand_like(teacher),prev,stage)
        expected=torch.maximum((y==1).float(),last*prev*(1.-stage))
        mem=F.binary_cross_entropy(pred,expected)
        total=loss.mean()+.03*loss.topk(10).values.mean()+mem
        total.backward()
        nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        opt.step();sch.step()
        if step%81==0 or step==N:
            with torch.no_grad():
                p=m(*b[:-1]).softmax(1);y0=b[-1]
                err=[int(((p.argmax(1)!=i)&(y0==i)).sum()) for i in range(3)]
                missing=int(((p.argmax(1)==1)&(y0!=1)).sum())
                combo=torch.tensor([[v,l,r,k]for v in (0.,1.)for l in (0.,1.)for r in (0.,1.)for k in (0.,1.)if not l or (not r and not k)])
                v,l,r,k=combo.T
                f=m.track(v,torch.stack([1.-l,l,l*0],1),r,k)
                dev=met((f-torch.maximum(l,v*r*(1.-k))).abs().max())
                risk=met(p[y0==2,1].max())
                cost=met(missing*2+err[1]+.001*sum(err)+dev*3+risk)
                if not best or cost<best['cost']:
                    best=dict(step=step,cost=cost,errors=err,spurious=missing,history=dev,hold_peak=risk)
                    params=copy.deepcopy(m.state_dict())
    log('fit',N,best)
    if not smoke:
        wh=pack('sense2.pt',dict(params=params,parent=sha(D/'ease.pt')))
        save('sense2_fit.json',dict(sha=wh,choice=best,seed=312,updates=N,batch=256,
             train=torch.bincount(a[-1]),val=torch.bincount(b[-1])))
def sense():
    p=D/'sense2.pt';ck=load(p)
    assert sha(p)==read(D/'sense2_fit.json')['sha'] and ck['parent']==sha(D/'ease.pt')
    m=Sense();m.load_state_dict(ck['params'])
    return m.eval().requires_grad_(False)
if __name__=='__main__':
    train(True);train(False)
    log('PASS')
