"""Counterfactual supervision of partial release during rapid opening and stalled elevated grasps.
A model sees the observation history, not a scripted delay, timer, current gate or width rule."""
from separation5 import *
DEFS={'rise':('gentle',.77,1.),'quiet':('contact',.72,1.3),'rest':('lift',.76,1.1)}
def lag_pairs(b,ix,rng,weight):
    n=len(ix);stamp=b['landmarks'][b['ep'][ix]]
    g=b['goal'][b['ep'][ix]].copy()
    h=b['prev'][ix].copy()
    h+=rng.normal(0,[7.,8.,6.,2.,3.,3.],(n,1,6))
    after=b['j'][ix]>=stamp[:,5]
    ans=np.ones(n,int)
    # During the rising or stalled partial opening the learner also sees high velocities,
    # including still images from subsequent parts of the successful demonstrations.
    w0=rng.uniform(31.5,37.,(n,1))
    current=rng.uniform(44.,52.6,(n,1))
    span=rng.uniform(1.,7.,(n,1))
    b0=np.maximum(0.,(np.arange(-7,1)[None]+span)/span)**rng.uniform(.42,2.1,(n,1))
    b0[:n//3]=1.
    w=w0+(current-w0)*b0+rng.normal(0.,.12,(n,8))
    zero=np.zeros((n,6))
    rec=assembly(b,ix,(h,w,g,ans,ans,zero,np.full(n,3.5*weight)),rng,False)
    # Conversely, show the same arm during an already completed, stable withdrawal.
    pos=(b['j'][ix]>=stamp[:,6])&(b['j'][ix]<=stamp[:,6]+4)&(b['phase'][ix]==3)
    take=ix[pos];m=len(take)
    hold=rng.uniform(54.,58.,(m,1))+rng.normal(0.,.15,(m,8))
    push=assembly(b,take,(h[pos],hold,g[pos],ans[pos],np.full(m,3),b['teacher'][take],np.full(m,1.9)),rng,True)
    return np.vstack([rec,push])
def evidence(b,k,seed):
    base,up,wt=DEFS[k]
    d,size=extended(b,base,seed)
    rng=np.random.default_rng(seed+931)
    stamps=b['landmarks'][b['ep']]
    delta=b['j']-stamps[:,3]
    take=np.flatnonzero(b['valid']&(delta>=-7)&(b['j']<=stamps[:,6]+16))
    hard=lag_pairs(b,rng.choice(take,18000),rng,wt)
    rows=d[:,248]==2
    # Vary the speed of withdrawal while keeping a small positive example for a separated block.
    d[rows,249:255]*=up
    # For phase boundaries around real drops use paired stationary completions.
    take=np.flatnonzero(b['valid']&(delta>=-6)&(b['j']<=stamps[:,5]+2))
    who=rng.choice(take,3400)
    h,w,g,p,z,y,wt=real(b,rng,who,False)
    h+=(.55*(g-h[:,2]))[:,None,:]
    w=rng.uniform(53.9,56.,(len(h),1))+rng.normal(0.,.22,(len(h),8))
    goal=np.zeros((len(h),6));goal[:,2]=3.4
    raised=assembly(b,who,(h,w,g,np.ones(len(h),int),np.full(len(h),2),goal,np.full(len(h),2.2)),rng,True)
    size.update(partial=len(hard),separated=len(raised))
    data=np.vstack([d,hard,raised])
    assert np.isfinite(data).all()
    return data,size
def run():
    init();audit_pre()
    b=bank('train')
    engine.make=lambda b,k:makeup(b,'glide')
    engine.population=evidence
    for k in DEFS:
        fit(b,k,True);fit(b,k,False)
    evaluate('val',[(tag,j)for tag in DEFS for j in range(300,2401,300)],'confirm_board')
    rank(['confirm_board'],'rank_confirm',3)
    emit('DONE',state()['station_files'])
if __name__=='__main__':run()
