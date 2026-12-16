"""Causal episode context for frozen MLR+IFA. Zero state only at the recording start."""
from fit_heads import *
from compare import arm_cost,jaw_cost
device='cuda'
class Context(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2))
        self.rnn=nn.GRU(128,128,2,dropout=.1,batch_first=True)
        self.head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,17))
    def forward(self,x):
        return self.head(self.rnn(self.inp(x))[0])
def pack(owner,idx):
    cols=[rows[np.argsort(idx[rows])] for k in np.unique(owner) for rows in [np.flatnonzero(owner==k)]]
    return np.array([np.pad(row,(0,max(map(len,cols))-len(row)),constant_values=-1) for row in cols])
def scores(j):
    return jaw_cost(j)
def unpack(raw,scale,q,mu,sd,gain):
    res=raw[:,:13]*np.r_[scale,1.]
    # A separate supervised estimate of the reference tool position.
    # The residual is expressed in local axes. No change to the grasp prediction.
    if gain:
        p,R=geo.fk(q[:,:6])
        diff=raw[:,13:16]*sd+mu-p
        res[:,6:9]+=gain*np.einsum('bji,bj->bi',R,diff)
    return res
def train(tag):
    task=tag.split('_')[0]
    data=source(task)
    q,a,mask,owner,cr,t=data
    d=np.load(D/(tag+'.npz'))
    tr,va,te=np.split(np.arange(len(d['idx'])),np.cumsum(d['splits'])[:-1])
    j=d['idx']
    ids=j[tr]
    cv=j[va]
    assert not set(owner[ids])&set(owner[cv])
    c,r=cr[ids].T
    grip=(ids>=c)&(ids<r)
    Y=np.column_stack([a[ids,:6]-q[ids,:6],geo.relative(q[ids,:6],a[ids,:6])])
    scale=np.maximum(1.e-6,np.percentile(abs(Y),97,axis=0))
    p=geo.fk(q[ids,:6])[0]
    pm,ps=np.mean(p,axis=0),np.std(p,axis=0)
    focus=(np.minimum(abs(ids-c),abs(ids-r))<=12)
    y=np.column_stack([Y/scale,grip,(p-pm)/ps,mask[ids],focus,ids>=r])
    torch.manual_seed(127)
    a1=pack(owner[ids],ids)
    b1=pack(owner[cv],cv)
    x=torch.as_tensor(d['features'].astype('float32'),device=device)
    mu=x[tr].mean(0)
    sd=x[tr].std(0).clamp_min(.002)
    x=(x-mu)/sd
    A=torch.as_tensor(a1,device=device)
    xt=x[tr][A]
    yt=torch.tensor(y,dtype=torch.float32,device=device)[A]
    vx=x[va][torch.as_tensor(b1,device=device)]
    net=Context(x.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.003,fused=True)
    vals={}
    for step in range(1,501):
        net.train()
        select=torch.randperm(len(a1),device=device)[:10]
        u=xt[select]
        yb=yt[select]
        # Drop observations at training time to reduce reliance on a single image.
        keep=(torch.rand((*u.shape[:2],1),device=device)>.10).float()
        z=net(u*keep)
        good=(A[select]>=0).float()
        valid=good*yb[:,:,16]
        weight=1+yb[:,:,17]*1.8
        motion=F.smooth_l1_loss(z[:,:,:12],yb[:,:,:12],beta=.25,reduction='none').mean(-1)
        jaw=F.binary_cross_entropy_with_logits(z[:,:,12],yb[:,:,12],reduction='none')
        xyz=F.smooth_l1_loss(z[:,:,13:16],yb[:,:,13:16],beta=.3,reduction='none').mean(-1)
        finish=F.binary_cross_entropy_with_logits(z[:,:,16],yb[:,:,18],reduction='none')
        same=(yb[:,1:,12]==yb[:,:-1,12]).float()*valid[:,1:]*valid[:,:-1]
        consistency=torch.diff(z[:,:,12].sigmoid(),dim=1).square()
        loss=(((motion*3+xyz*.55+.25*finish)*good+jaw*valid)*weight).sum()/good.sum()+.6*(consistency*same).sum()/good.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step in [50,100,200,300,400,500]:
            assert torch.isfinite(loss)
            net.eval()
            with torch.no_grad():pred=net(vx).cpu().numpy()
            U=np.zeros((len(cv),17))
            U[b1[b1>=0]]=pred[b1>=0]
            vals[step]={}
            for gain in [0.,.1,.25]:
                out=unpack(U,scale,q[cv],pm,ps,gain)
                vals[step][str(gain)]=metrics(task,cv,data,d['pred'][va].astype(float),out)
            torch.save(dict(net=net.state_dict(),mean=mu,std=sd,scale=torch.tensor(scale),pm=torch.tensor(pm),ps=torch.tensor(ps),source=str(d['sha'])),D/f'{tag}_context{step}.pt')
    save(D/f'{tag}_seq.json',vals)
    print(tag,'complete',time.ctime(),flush=True)
def select(tag):
    val=read(D/f'{tag}_seq.json')
    arms=['raw','joint','tool']
    options=[]
    for step,g in val.items():
        for gain,m in g.items():
            for a in arms:
                if a!='tool' and float(gain):continue
                hits,n=m['pair'].get(a+'_classification',[1,1])
                cost=arm_cost(m['arm'][a])+jaw_cost(m['jaw']['classification'])+3*(1-hits/n)
                options.append((round(cost,6),int(step),float(gain),a))
    def best(name):
        cost,step,gain,a=min(o for o in options if name==o[3] or name=='best')
        return dict(cost=cost,step=step,gain=gain,arm=a)
    return {n:best(n) for n in arms+['best']}
def predict(tag,spec,feat,q,owner,idx):
    obj=torch.load(D/f"{tag}_context{spec['step']}.pt",map_location='cpu',weights_only=True)
    net=Context(feat.shape[1])
    net.load_state_dict(obj['net'])
    J=pack(owner,idx)
    with torch.no_grad():
        x=(torch.tensor(feat,dtype=torch.float32)-obj['mean'])/obj['std']
        net.eval()
        p=net(x[J]).numpy()
        if len(J)==1:
            np.testing.assert_allclose(net(x[J[:,:20]]).numpy(),p[:,:20],atol=1.e-4)
    U=np.zeros((len(q),17))
    U[J[J>=0]]=p[J>=0]
    return unpack(U,obj['scale'].numpy(),q,obj['pm'].numpy(),obj['ps'].numpy(),spec['gain'])
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(2)
    for tag in ['B3_100','I1_31','B1_31','B3_10','B3_4','B3_7']:
        if not (D/f'{tag}_seq.json').exists():train(tag)
