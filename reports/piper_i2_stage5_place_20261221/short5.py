"""Local, diagnostic-only response estimates. No field-derived coefficient enters the policy.
Fit on each record's past movements, check on its old release edge, then compare short responses
from identical positions and histories. The proposed commands use the original image and state stream."""
from release5 import *
def regress(b,end):
    q=np.rad2deg(b['meas'][:,:6]);u=np.rad2deg(b['sent'][:,:6])
    ix=np.arange(2,end-1)
    w=np.stack([u[ix]-q[ix],u[ix-1]-q[ix],q[ix]-q[ix-1]],2)
    goal=q[ix+1]-q[ix]
    A=[]
    for i in range(6):
        x=w[:,i];G=x.T@x
        A.append(np.linalg.solve(G+np.eye(3)*.0125*np.trace(G),x.T@goal[:,i]))
    a=np.asarray(A)
    err=goal-np.einsum('nki,ki->nk',w,a)
    return a,dict(n=len(ix),end=end,train_err=np.sqrt(np.mean(err**2)),stationary=np.sqrt(np.mean(goal**2)),
      first_gain=np.median(a[:,0]),steady_gain=np.median(a[:,0]+a[:,1]))
def experiment(b,u,id0,h,reg,g):
    # Old or candidate predictions on fixed, identical inputs for a short horizon.
    a=b['meas'][id0-1,:6].copy()
    q=b['meas'][id0,:6].copy()
    prev=b['sent'][id0-1].tolist()
    for i in range(id0,id0+h):
        current=q.tolist()+[b['meas'][i,6]]
        try:
            cmd=bounded_i1_target(u[i].tolist(),current,prev,b['t'][i]-b['t'][i-1],b3_tracking=True,arm_only=True)
        except TargetGuardFault:return None
        d=np.c_[cmd-q,np.array(prev[:6])-q,q-a]
        change=(d*reg).sum(1)
        a,q=q,q+change
        prev=cmd+[u[i,6]]
    obs=b['meas'][id0,:6]
    p=pose(np.stack([obs,q,b['meas'][id0+h,:6]]))[:,:3]
    n=g[:2]-p[0,:2];n/=np.linalg.norm(n)
    return np.r_[(p[1,:2]-p[0,:2])@n,(p[2,:2]-p[0,:2])@n,np.linalg.norm(p[1,:2]-p[2,:2]),p[1]-p[0]]
def check(i):
    b=cached(i);z=np.load(D/f'chosen{i}.npz')
    info=get('release_field')['records'][i];x=field_data(b)
    lo,hi=info['actual'];ix=np.arange(lo,hi)
    meas=pose(b['meas'][ix,:6])[:,:3]
    t=x['goal'][0]
    g=t[:2]-meas[:,:2];g/=np.linalg.norm(g,axis=1)[:,None]
    def commands(u):
        pos=pose(u[ix,:6])[:,:3];last=pose(u[ix-1,:6])[:,:3]
        v=((pos[:,:2]-meas[:,:2])*g).sum(1);r=((pos[:,:2]-last[:,:2])*g).sum(1)
        return dict(toward=sum(v>0),n=len(v),mean=v.mean(),min=v.min(),max=v.max(),delta=pos.mean(0)-meas.mean(0),
          ordered=sum(r>0),step=r.mean())
    a=commands(b['sent']);p=commands(z['chrono'])
    coef,tr=regress(b,x['pick'])
    assert x['pick']<lo
    summary=[]
    for horizon in [3,5,9]:
        values=[];errors=0
        for id0 in ix:
            old=experiment(b,b['p'],id0,horizon,coef,t)
            new=experiment(b,z['final'],id0,horizon,coef,t)
            if old is None or new is None:errors+=1;continue
            values.append((old,new))
        d=np.array(values)
        if not len(d):
            summary.append(dict(h=horizon,n=0,faults=errors));continue
        s=d[:,1,0]-d[:,0,0]
        summary.append(dict(h=horizon,n=len(d),faults=errors,elapsed_ms=1000.*np.median(b['t'][ix+horizon]-b['t'][ix]),
         old_toward=sum(d[:,0,0]>0),old_mean=np.mean(d[:,0,0]),recorded_toward=sum(d[:,0,1]>0),recorded_mean=np.mean(d[:,0,1]),
         baseline_error=np.median(d[:,0,2]),baseline_error_p90=np.percentile(d[:,0,2],90),proposed_toward=sum(d[:,1,0]>0),
         proposed_mean=np.mean(d[:,1,0]),xyz=np.mean(d[:,1,3:],0),benefit=np.median(s),better=sum(s>0)))
    return dict(fit=tr,id=i,old=a,new=p,measured_motion=meas[-1]-meas[0],offset=summary)
if __name__=='__main__':
    init();equipment()
    v=[check(i)for i in range(2)]
    out('local_response',v)
    for s in v:emit(s['fit'],s['offset'][1])
