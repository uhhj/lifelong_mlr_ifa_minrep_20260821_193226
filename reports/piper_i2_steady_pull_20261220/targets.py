"""Training-only 3-step targets and geometry, with immutable validation partitions."""
from segments import *

def get(sp):
    parts=[]
    for name in ['rail','supp']:
        path=sp+'_'+name
        assert sha(D/(path+'.pt'))==read(D/(path+'.json'))['sha']
        parts.append(load(D/(path+'.pt')))
    a,b=parts
    return {k:torch.cat([v,b[k] if k in b else v[b['row']]])for k,v in a.items()if k!='n'}

def build(sp):
    b=get(sp)
    keys=('q','reference','future','src','stage','kind','rel','group','row','valid','ok')
    q,r,f,src,t,k,rel,g,row,good,ok=[numpy(b[n])for n in keys]
    n=len(q);obs=q[:,:6].astype(float);source_q=r[:,:6].astype(float)
    x=fk(obs)[0];xref=fk(source_q)[0]
    step=geom(source_q,f.astype(float))
    clean=k==0
    active=good&ok
    if sp=='train':
        # Derive an outward velocity profile from the training demos alone.
        m=(t==PULL)&(src==0)&clean&active
        grid=np.arange(20.,261.,5.)
        dy=step[m,1]
        y=xref[m,1]
        window=np.exp(-.5*((grid[:,None]-y[None])/10.)**2)
        flow=(window@dy)/window.sum(1)
        ref=dict(grid=grid,flow=flow,level=np.median(xref[m,2]),center=np.median(xref[m,0]),
              opening_y=np.median(xref[(t==OPEN)&(src==0)&clean&active,1]),samples=int(m.sum()))
        save('reference.json',ref)
    ref=read(D/'reference.json')
    level=ref['level']
    speed=np.interp(xref[:,1],ref['grid'],ref['flow'])
    tr=step.copy()
    short=step.copy()
    drift=x-xref
    # The raw future displacement is unaffected by a perturbation of the
    # observed pose. The corrective term belongs only to the training target.
    close=t==CLOSE
    tr[close,0]=.10*step[close,0]-.025*drift[close,0]
    tr[close,1]=.28*step[close,1]+.08*(215.-xref[close,1])
    tr[close,2]=.08*step[close,2]+.025*(level-x[close,2])
    tr[close,3:]*=.25
    pull=t==PULL
    tr[pull,0]=.06*step[pull,0]-.016*drift[pull,0]
    tr[pull,1]=.42*step[pull,1]+.58*speed[pull]
    tr[pull,2]=.055*step[pull,2]+.038*(level-x[pull,2])+.08
    tr[pull,3:]*=.66
    release=t==OPEN
    tr[release]=.075*step[release]
    tr[release,2]=.012*(level-x[release,2])
    tr[release,0]=.02*step[release,0]
    departing=t==EXIT
    tr[departing,0]=.6*step[departing,0]
    tr[departing,1]=.84*step[departing,1]
    tr[departing,2]=.85*step[departing,2]+.08*(xref[departing,2]-x[departing,2])
    tr[departing,3:]*=.8
    lost=t==FREE
    tr[lost]=.035*step[lost]
    tr[lost,0]=0.
    tr[lost,2]=.1
    app=(t==APP)&(~clean)
    tr[app,:3]=step[app,:3]-drift[app]*np.array([.19,.08,.08])
    tr[app,0]=.14*step[app,0]-.185*drift[app,0]
    tr[app,3:]-=.095*geom(source_q[app],obs[app])[:,3:]
    short[app]=tr[app]
    short[lost]=tr[lost]
    def to_dq(path):
        # Two local inverse-kinematics refinements only for target generation.
        base=inverse(obs,path)
        return base+inverse(obs+base,path-geom(obs,obs+base))
    dv=to_dq(tr)
    base=to_dq(short)
    active &= ((np.isfinite(dv)).all(1)&(np.isfinite(base)).all(1))
    j=jacobian(obs)
    assert np.isfinite(j).all() and np.isfinite(dv).all()
    def f32(v):return torch.as_tensor(v,dtype=torch.float32)
    result=dict(dq=f32(dv),future=f32(base),jac=f32(j),x=f32(x),shift=f32(drift),
                ref=f32(tr),step=f32(step),active=torch.from_numpy(active))
    path=sp+'_goals.pt'
    pt(path,result)
    def part(ix):
        return dict(n=int(ix.sum()),raw=rnd(step[ix,:3].mean(0)),target=rnd(tr[ix,:3].mean(0)),
            p90_mm=rnd(np.percentile(abs((geom(obs[ix],obs[ix]+dv[ix])-tr[ix])[:,:3]),90,axis=0)),
            p99_deg=rnd(np.percentile(abs(np.degrees(dv[ix])),99)))
    info=dict(sha=sha(D/path),n=n,sp=sp,eligible=int(active.sum()),excluded=int((~active).sum()),
              summary={LABELS[i]:part(active&(t==i)) for i in range(7)})
    save(sp+'_goals.json',info)
    print(sp,n,info['eligible'],info['summary']['pull'],flush=True)

if __name__=='__main__':
    init(False)
    for sp in sys.argv[1:]:
        if sp=='test':assert (D/'selected.json').exists()
        build(sp)
    assert unchanged()
