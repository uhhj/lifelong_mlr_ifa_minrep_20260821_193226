"""Local response regression from the 15 training recordings.
Use smooth interaction features to avoid extrapolating a global correction.
No learned curves are looked up at run time.
"""
from derivatives import *
def radial(X,key):
    y,f=func(X)
    z=X[:,2:3]
    e=np.exp(-.5*((y[:,None]-np.arange(86.,233.,10)[None])/10.5)**2)
    radii=dict(local=6.,coupled=6.5,hybrid=5.2,slow=8.,fine=3.9)
    r=radii[key]
    loc=np.exp(-.5*((z-np.array([12.,18.,24.,30.])[None])/r)**2)
    if key in ('local','slow','fine'):v=loc
    else:
        terms=f[:,[3,4,5,6]] if key=='coupled'else f[:,[4,5]]
        v=np.c_[loc,(loc[:,:,None]*terms[:,None,:]).reshape(len(z),-1)]
    return (e[:,:,None]*v[:,None,:]).reshape(len(y),-1)
def fit_all(b):
    ids,errors,J=influence(b)
    x=feature(b)
    u,back=np.unique(ids.reshape(-1),return_inverse=True)
    weight=np.sqrt([.38,1.,.18])
    out=[]
    for key in ['local','slow','fine','coupled','hybrid']:
        phi=radial(x[u],key)
        matrix=phi[back.reshape(ids.shape)]
        d=np.einsum('ntk,nkj->ntj',J[:,:,1,:,1],matrix)
        a=(d*weight[None,:,None]).reshape(-1,d.shape[-1])
        b0=(-errors[:,:,1]*weight[None]).ravel()
        G=a.T@a+.72*(phi.T@phi)
        rhs=a.T@b0
        for alpha in (3.,24.,88.):
            c=np.linalg.solve(G+alpha*np.eye(len(G)),rhs)
            out.append(dict(key=key,alpha=alpha,coefs=c,range=stats(phi@c)))
    return out
def main():
    begin()
    base=source_model().policy_head
    b=Context('train',base)
    rows=fit_all(b)
    a=Context('val',base)
    ids,r,g=influence(a)
    x=feature(a)
    u,ix=np.unique(ids.reshape(-1),return_inverse=True)
    for row in rows:
        z=radial(x[u],row['key'])@row['coefs']
        err=r[:,1,1]+(g[:,1,1,:,1]*z[ix.reshape(ids.shape)]).sum(1)
        row['valid']=[float(abs(err).mean()),int((err<-2).sum()),int((err>2).sum())]
        print(row['key'],row['alpha'],rnd(row['valid'],3))
    assert verify()
    write('radial',dict(fit=rows,source='historical_train',n=b.true_n,at=clock()))
    print('PASS RADIAL')
if __name__=='__main__':main()
