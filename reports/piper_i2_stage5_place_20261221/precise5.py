"""Match the distribution of the slowly approaching gripper to the demonstration landing zone.
All target regions are for augmented training examples only. No decoding rules."""
from resample5 import *
import resample5 as pairs
TRIALS={'spot':(11,14,.84,1.),'soft':(12,12,.94,.68),'land':(9,10,1.05,.9),'fine':(8,9,.92,.65)}
def landing(b,idx,rng,params):
    n=len(idx);rad,high,speed,wt=params
    g=b['goal'][b['ep'][idx]].copy()
    g[:,1]+=rng.normal(0,7,n)
    std=rng.choice([5.,10.,18.,28.],n)[:,None]
    u=rng.normal(0,1,(n,6))*np.array([1,1,1.1,.19,.2,.2])
    u*=std
    u[:,2]+=rng.uniform(0.,11.,n)
    u[:,3:]+=rng.normal(0,[4,6,4],(n,3))
    d=np.linalg.norm(u[:,:2],axis=1)
    scale=1-np.exp(-(d/53.)**2)
    zclear=scale*46.
    # Draw realistic approaches in addition to arbitrary velocity offsets.
    v=rng.normal(0,[1.6,1.6,2.,1,1,1],(n,6))
    v-=u*rng.beta(.5,1.,(n,1))*.20
    v[:,2]+=scale*6.
    v*=rng.uniform(.1,1.3,(n,1))
    h=g[:,None,:]+u[:,None,:]+v[:,None,:]*np.linspace(-2,0,3)[None,:,None]
    d0=np.linalg.norm(v[:,:3],axis=1)
    first=(d<rad)&(abs(u[:,2])<high)&(d0<6.5)
    y=-.245*u-.14*v
    y[:,2]=.23*(zclear-u[:,2])-.14*v[:,2]
    y[:,3:]*=.32
    y*=speed
    y[first]=0.
    w=rng.normal(34.1,1.35,(n,1))+rng.normal(0,.23,(n,8))
    rows=assembly(b,idx,(h,w,g,np.zeros(n,int),first.astype(int),y,np.where(first,3.,2.)),rng,True)
    return rows
def feature_data(b,k,seed):
    params=TRIALS[k]
    d,stats=pairs.fields(b,'glide',seed)
    n=stats['real']*4
    rng=np.random.default_rng(seed+97)
    # Keep every real sequence; replace coarse perturbations close to the goal.
    rad=np.linalg.norm(d[:,:2],axis=1)
    skip=(np.arange(len(d))>=n)&(d[:,49]==1)&(rad<40.)
    d=d[~skip].copy()
    stats.update(coarse_replaced=int(skip.sum()))
    stamps=b['landmarks'][b['ep']]
    t=b['j']-stamps[:,3]
    idx=np.flatnonzero(b['valid']&(t>=-30)&(b['j']<stamps[:,6]))
    extra=landing(b,rng.choice(idx,34500),rng,params)
    # Re-anchor a subset of the positive human transitions without changing the underlying split.
    take=np.flatnonzero(b['valid']&(t>=0)&(t<=4)&(b['phase']==1))
    who=rng.choice(take,5000)
    h,w,g,p,z,y,wt=real(b,rng,who,False)
    bias=(g-h[:,-1])*rng.uniform(.24,1.,(len(h),1));h+=bias[:,None,:]
    ww=rng.uniform(32.,37.,(len(h),1))+rng.normal(0.,.17,(len(h),8))
    opens=assembly(b,who,(h,ww,g,np.zeros(len(h),int),z,y,wt*.65),rng,False)
    # Include opened panel observations with fingers pushed apart but not yet clear.
    slow=rng.choice(idx,5500)
    h,w,g,p,z,y,wt=delayed(b,rng,slow,2.6)
    w=rng.uniform(44.,50.7,(len(h),1))-np.linspace(1.,0.,8)*rng.beta(.6,1.,(len(h),1))*9
    slow=assembly(b,slow,(h,w,g,p,z,y,wt),rng,True)
    d[:n,-1]*=params[3]
    stats.update(fine=len(extra),open=len(opens),resisting=len(slow))
    rows=np.concatenate([d,extra,opens,slow])
    assert np.isfinite(rows).all()
    return rows,stats
def run():
    init();audit_pre()
    b=bank('train')
    engine.make=lambda b,k:makeup(b,'glide')
    engine.population=feature_data
    for k in TRIALS:
        fit(b,k,True);fit(b,k,False)
    evaluate('val',[(tag,j)for tag in TRIALS for j in range(300,2401,300)],'precise_board')
    emit('DONE',state()['station_files'])
if __name__=='__main__':run()
