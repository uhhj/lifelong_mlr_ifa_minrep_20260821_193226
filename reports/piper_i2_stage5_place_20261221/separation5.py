"""Correct for the mismatch between a release request and late measured separation.
The counterfactual windows are built only from the original fifty training trajectories.
This module changes the training distribution, not the deployed routing or action decoder."""
from precise5 import *
from rank5 import rank
SHAPES={'contact':('spot',1.,.83),'lift':('land',1.,1.),'gentle':('soft',.68,.77),'stable':('spot',.60,1.25)}
def contrasted(b,idx,rng,rise,prior):
    n=len(idx)
    stamp=b['landmarks'][b['ep'][idx]]
    h=b['prev'][idx].copy()
    g=b['goal'][b['ep'][idx]].copy()
    g[:,1]+=rng.normal(0.,5.,n)
    r=rng.uniform(0.,1.,(n,1))
    drift=rng.normal(0,[24,27,18,4,4,5],(n,6))
    h+=(r*(g-h[:,2])+drift)[:,None]
    v=rng.normal(0.,[2.,2.,2.,1.,1.,1.],(n,1,6))
    motion=h-h[:,2:3]
    h+=(v*np.linspace(-1.,0.,3)[None,:,None]-motion)*rng.uniform(0.,1.,(n,1,1))
    w0=rng.uniform(31.,37.,(n,1))
    w1=rng.uniform(34.,50.6,(n,1))
    w1[:n//3]=rng.uniform(47.,50.8,(n//3,1))
    previous=rng.uniform(0.,1.,(n,1))**2.
    w=w1-(w1-w0)*previous*np.linspace(1.,0.,8)
    w+=rng.normal(0.,.15,(n,8))
    y=np.zeros((n,6));prev=np.ones(n,int)
    a=assembly(b,idx,(h,w,g,prev,prev,y,np.full(n,2.2*prior)),rng,True)
    # In a matched view at the drop location only, train a small first lift on
    # a real change of the measured opening; retain the original pushing examples.
    choose=(b['j'][idx]<=stamp[:,6]+3)&(np.linalg.norm(h[:,2,:2]-g[:,:2],axis=1)<47)&(h[:,2,2]<g[:,2]+34.)
    q=idx[choose];m=len(q)
    w2=rng.uniform(52.7,57.,(m,1))-rng.uniform(0.,6.,(m,1))*np.linspace(1.,0.,8)
    moves=np.flatnonzero(b['valid']&(b['phase']==2)&(b['teacher'][:,2]>2.)&(b['teacher'][:,2]<12.))
    upward=b['teacher'][rng.choice(moves,m)].copy()
    up=(np.median(b['teacher'][moves],0)*.90+.10*upward)*np.array([.055,.12,.72,.1,.1,.1])*rise
    z=assembly(b,q,(h[choose],w2,g[choose],prev[choose],np.full(m,2),up,np.full(m,2.)),rng,True)
    return np.vstack([a,z])
def extended(b,k,seed):
    base,up,importance=SHAPES[k]
    d,count=feature_data(b,base,seed)
    stamp=b['landmarks'][b['ep']]
    pool=np.flatnonzero(b['valid']&(b['j']>=stamp[:,3]-8)&(b['j']<stamp[:,6]+37))
    rng=np.random.default_rng(seed+333)
    panel=contrasted(b,rng.choice(pool,23000),rng,up,importance)
    # Real covered and uncovered drop-zone states with an opening already requested.
    ids=np.flatnonzero(b['valid']&(b['j']>=stamp[:,3])&(b['j']<stamp[:,5]))
    ix=rng.choice(ids,4200)
    h,w,g,p,z,y,wt=real(b,rng,ix,False)
    hold=assembly(b,ix,(h,w,g,np.ones(len(ix),int),z,y,np.full(len(ix),3.5)),rng,False)
    # A human release decision can precede motion of the fingers.
    ix=rng.choice(ids,3800)
    h,w,g,p,z,y,wt=real(b,rng,ix,False)
    h+=(rng.uniform(.08,.5,(len(ix),1))*(g-h[:,2]))[:,None,:]
    w=rng.normal(34.,1.,(len(ix),1))+rng.normal(0,.16,(len(ix),8))
    first=assembly(b,ix,(h,w,g,np.zeros(len(ix),int),z,y,np.full(len(ix),2.)),rng,False)
    data=np.vstack([d,panel,hold,first])
    count.update(mismatch=len(panel),loaded=len(hold),prompt=len(first))
    assert np.isfinite(data).all()
    return data,count
def run():
    init();audit_pre()
    b=bank('train')
    engine.make=lambda b,k:makeup(b,'glide')
    engine.population=extended
    for k in SHAPES:
        fit(b,k,True);fit(b,k,False)
    evaluate('val',[(tag,j)for tag in SHAPES for j in range(300,2401,300)],'separation_board')
    rank(['separation_board'],'rank_separation',3)
    emit('DONE',state()['station_files'])
if __name__=='__main__':run()
