"""Data-derived response labels. Estimate influences for individual calls and
predict the needed residual from the measured history of old training runs.
No optimizer here reads the six development traces or held-out demonstrations.
"""
from origin import *
from contexts import *
def feature(b):
    # Only observations, no future signals. The future response is a training target.
    p=b.loc
    vel=numpy(b.speed);long=numpy(b.slow)
    return np.c_[p,vel,long,np.degrees(b.q)]
def influence(b):
    seq=numpy(b.h_seq[:b.true_n])
    flat=seq.ravel();shape=seq.shape
    delta0=b.before[b.h_seq[:b.true_n]]
    q=b.q[flat]
    # Stable infinitesimal directions. Re-evaluate nonlinear kinematics inside h_roll.
    basis=[]
    for j in [0,2]:
        axis=np.zeros((len(q),6));axis[:,j]=1.
        basis.append(inverse(q+numpy(delta0).reshape(-1,6),axis))
    u=gpu(np.stack(basis,2).reshape(-1,6,6,2)).float()
    z=torch.zeros((b.true_n,6,2),device='cuda',requires_grad=True)
    a=delta0+(u*z[:,:,None]).sum(-1)
    ind=b.h_all[:len(a)]
    r0,_=b.h_roll(a,ind)
    d=r0[:,:,::2]
    g=[]
    for k in range(3):
        g.append(torch.stack([torch.autograd.grad(d[:,k,t].sum(),z,retain_graph=True)[0]for t in range(2)],1))
    g=numpy(torch.stack(g,1))
    data=numpy(d)
    assert np.isfinite(g).all()
    return seq,data,g
def func(X):
    # Low-dimensional standardized spatial basis and geometry/velocity interactions.
    x,y,z=X[:,:3].T
    a=np.tanh((x-218.)/27.)
    b=np.tanh((z-23.)/13.)
    c=np.tanh((X[:,14]+55.)/29.)
    vy=np.tanh(X[:,4]/5.)
    vx=np.tanh(X[:,3]/2.)
    vz=np.tanh(X[:,5]/1.85)
    lz=np.tanh(X[:,8]/3.45)
    r=np.tanh((X[:,10]-85.)/18.)
    f=np.c_[a,b,c,vx,vy,vz,lz,r]
    return y,f
def design(X,method):
    y,f=func(X)
    centers=np.arange(85,235,9)[None]
    dy=y[:,None]-centers
    exp=np.exp(-.5*(dy/10.5)**2)
    group=1.46*np.exp(-.5*(dy/15.)**2)
    if method=='depth':return exp
    if method=='height':vals=f[:,[1,4,5]]
    elif method=='dynamic':vals=f[:,[3,4,5,6]]
    elif method=='joint':vals=f
    elif method=='position':vals=f[:,[0,1,7]]
    else:raise ValueError(method)
    return np.c_[exp,(group[:,:,None]*vals[:,None,:]).reshape(len(y),-1)]
def estimate(b):
    ids,r,g=influence(b)
    x=feature(b)
    u=np.unique(ids)
    span=[.32,1.,.23]
    gram=[[],[]]
    for i in range(2):
        target=[]
        for k in range(3):
            target.append(-r[:,k,i]*math.sqrt(span[k]))
        target=np.concatenate(target)
        for method in ['depth','position','height','dynamic','joint']:
            input0=design(x[u],method)
            basis=input0[np.searchsorted(u,ids)]
            z=np.concatenate([np.einsum('ij,ijd->id',g[:,k,i,:,i],basis)*math.sqrt(span[k]) for k in range(3)],0)
            for ridge in [12.,53.,150.]:
                # Tikhonov regularization on coefficient and prediction magnitudes.
                A=z.T@z+np.eye(z.shape[1])*ridge+.72*input0.T@input0
                c=np.linalg.solve(A,z.T@target)
                row=dict(axis=i,method=method,ridge=ridge,coefs=c,train=stats(input0@c))
                gram[i].append(row)
    return gram
def pred(X,entry):
    c=np.array(entry['coefs'])
    return design(X,entry['method'])@c
def analyze():
    begin()
    base=source_model().policy_head
    train=Context('train',base)
    out=estimate(train)
    valid=Context('val',base)
    ids,r,g=influence(valid)
    features=feature(valid)
    for i,terms in enumerate(out):
        for row in terms:
            d=pred(features,row)[ids]
            a=r[:,1,i]+(g[:,1,i,:,i]*d).sum(1)
            row['validation']=[float(abs(a).mean()),int((a<-2).sum()),int((a>2).sum())]
        print(i,[(v['method'],v['ridge'],rnd(v['validation'],3)) for v in terms],flush=True)
    assert verify()
    write('surface',dict(coeffs=out,derivative='nominal response of each historical call',
         source='train',validation='original_val_only',n=train.true_n,at=clock()))
    print('PASS SENSORS')
if __name__=='__main__':analyze()
