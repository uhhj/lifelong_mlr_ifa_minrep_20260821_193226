"""Learn to distinguish transient width, recovery and ordinary holds."""
from learn import *
def context(st,x,v,low,prior):
    w=st[:,:,-1]
    a=w[:,-1]
    return np.c_[((x-[213,164,36])/[50,86,46]),v/15,low/35,
        a/17,prior/23,(w[:,0]-a)/16,(w[:,-4]-a)/9,(w[:,-2]-a)/4,
        (w.min(1)-a)/16,(w.max(1)-a)/16,
        np.exp(-.5*((a[:,None]-np.arange(4,31,2))/1.6)**2),
        np.exp(-.5*((prior[:,None]-np.arange(4,18,2))/1.7)**2)]
def contact_net(n):
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,40),nn.SiLU(),nn.Linear(40,4))
def fit():
    torch.manual_seed(170)
    rng=np.random.default_rng(170)
    tables=[]
    for m in train:
        ix=windows(m)
        low=np.minimum.accumulate(positions(np.arange(m['start'],m['stop']))[:,1])
        past=np.maximum(m['start'],ix[:,None]+np.arange(-39,1))
        prior=state[past,6].min(1).astype(float)
        tables.append((ix,low[ix-m['start']],prior,ix-m['close'],phase(m,ix)))
    ix,low,prior,c,ph=map(np.concatenate,zip(*tables))
    x=positions(ix)
    v=x-positions(ix-7)
    st=state[ix[:,None]+np.arange(-7,1)].astype(float)
    def make(mask,n,mode):
        j=np.arange(len(ix)) if mask is None else rng.choice(np.flatnonzero(mask),n)
        n=len(j)
        a=x[j].copy()
        b=v[j].copy()
        w=st[j].copy()
        pr=prior[j].copy()
        tag=np.zeros(n,dtype=int)
        if mode!='clean':
            a+=rng.normal(0,[9,9,6],(n,3))
            b+=rng.normal(0,[2,3,2],(n,3))
        if mode in ('hold','settling'):
            stable=rng.uniform(8.1,25,(n,1))
            shift=stable+rng.uniform(0,1,(n,1))
            if mode=='settling':shift=rng.uniform(23,64,(n,1))
            w[:,:,6]=stable+(shift-stable)*np.linspace(1,0,8)**1.5+rng.normal(0,.12,(n,8))
            pr=w[:,:,6].min(1)
        if mode=='crossing':
            # Travelling through contact toward an empty closure, with no settling.
            start=rng.uniform(26,51,(n,1))
            end=rng.uniform(8.4,15,(n,1))
            w[:,:,6]=end+(start-end)*np.linspace(1,0,8)+rng.normal(0,.28,(n,8))
            tag[:]=1
            pr=w[:,:,6].min(1)
        if mode in ('empty','reopen'):
            # A recent empty close and inconsistent evidence while retrying.
            tag[:]=2
            a+=rng.normal([0,-17,-9],[9,17,6],(n,3))
            b+=rng.normal([0,0,0],[6,7,5],(n,3))
            pr=rng.uniform(4.6,6.7,n)
            if mode=='empty':
                w[:,:,6]=pr[:,None]+rng.uniform(0,22,(n,1))*np.linspace(1,0,8)**1.5
            else:
                start=rng.uniform(5,48,(n,1))
                end=rng.uniform(6,53,(n,1))
                w[:,:,6]=end+(start-end)*np.linspace(1,0,8)
        if mode=='returned':
            # A real grasp immediately following a retry can settle and resume pulling.
            pr=rng.uniform(4.6,6.7,n)
            w[:,:,6]=rng.uniform(10,19,(n,1))+rng.normal(0,.1,(n,8))
            b+=rng.normal([0,-8,0],[2,3,2],(n,3))
        return context(w,a,b,low[j],pr),tag,np.isin(ph[j],[5,6,7])
    hand=(c>=9)&(c<=31)
    rows=[make(None,0,'clean')]
    for mode,n in [('hold',5900),('settling',4300),('crossing',2900),('empty',3000),
                   ('reopen',7800),('returned',1400)]:
        rows.append(make(hand,n,mode))
    X,K,P=map(np.concatenate,zip(*rows))
    X=torch.tensor(X,dtype=torch.float32)
    K=torch.tensor(K)
    P=torch.tensor(P,dtype=torch.float32)
    model=contact_net(X.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    trace=[]
    for epoch in range(20):
        total=0.
        for j in torch.randperm(len(X)).split(512):
            y=model(X[j])
            loss=F.cross_entropy(y[:,:3],K[j])+.4*F.binary_cross_entropy_with_logits(y[:,3],P[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(j)
        trace.append(total/len(X))
    torch.save(model.state_dict(),here/'contact.pt')
    dump('context.json',dict(loss=trace,original=len(ix),total=len(X),classes=np.bincount(K.numpy()).tolist(),seed=170))
    print(len(X),trace[-1])
@torch.inference_mode()
def read_context(pack,x,v,low):
    widths=pack['st'][:,:,6]
    prior=np.array([widths[max(0,j-4):j+1].min()for j in range(len(widths))])
    data=context(pack['st'].astype(float),x,v,low,prior)
    model=contact_net(data.shape[1])
    model.load_state_dict(torch.load(here/'contact.pt',weights_only=True,map_location='cpu'))
    out=model.eval()(torch.tensor(data,dtype=torch.float32))
    return out[:,:3].softmax(1).numpy().astype(float),out[:,3].sigmoid().numpy().astype(float)
if __name__=='__main__':fit()
