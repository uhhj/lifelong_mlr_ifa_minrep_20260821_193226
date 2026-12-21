"""Compute the wrist projection residual at the first observed pose. Augment translations, attitude and missed grasps."""
from front41 import *
def origin(p):
    return np.c_[np.ones(len(p)),p[:,:6]]
def start_fit(p):
    q=origin(p);w=p[:,16];y=p[:,12:14]
    for _ in range(9):
        beta=np.linalg.lstsq(q*w[:,None],y*w[:,None],rcond=None)[0]
        w=np.exp(-np.linalg.norm(y-q@beta,axis=1)/12.)
    return beta
def shift(p,beta):
    return p[:,12:14]-origin(p)@beta
def available(x,s):
    # Pose, shaft and exposure, plus observation motion. No track IDs or clocks.
    f=servo(x)
    return np.c_[f,np.tanh(s/14.)].astype('f')
def compose(sp,seed):
    a,im,x=first(sp)
    if sp=='train':
        beta=start_fit(x[a['j0']]);put('origin',beta=beta)
    else:beta=data('origin')['beta']
    initial=shift(x[a['j0']],beta)[a['e']]
    # Take genuine windows and the matched perturbation set; extend with omitted slow approaches.
    src=data('front_'+sp);i=src['idx'];xt=src['inputs']
    rng=np.random.default_rng(seed)
    base=(src['labels']==0)
    j=a['j'];c=a['c'];r=a['r'];ok=a['mask']&(r<8)
    s=initial[i].copy()
    n=len(i);u=rng.random(n)
    # Simulate opposite image offsets. These examples include a range of displaced start images, not a session identity.
    moved=(~base)&(u<.62)
    # X displacement of shaft and approach disturbance in companion synthetic poses.
    high=xt[:,2]>.1
    s[moved]=rng.normal(size=(sum(moved),2))*[5,6]+np.where(high[moved,None],[-19.,8.],[18.,-6.])
    stack=[(np.c_[xt,np.tanh(s/14)].astype('f'),src['labels'],src['wt'],src['idx'])]
    def add(h,z,origin_,label,weight):
        stack.append((available(z,origin_),np.full(len(z),label,dtype='int64'),np.full(len(z),weight,dtype='f'),h))
    # Slower arrivals, camera offsets and limited elbow visibility. Compare healthy poses to high/low misses.
    for kind in range(10):
        good=ok&(r<-2)&(c<4)&(c>=-42)&(x[:,11]>43)
        if kind in (1,3,4,6,8):good&=(c>=-10)
        h=rng.choice(np.flatnonzero(good),3300)
        n=len(h);rnd=lambda a,b:rng.uniform(a,b,n)
        z=x[h].copy();s=rng.normal(size=(n,2))*[3,4]
        z[:,6:9]*=rnd(.02,.92)[:,None]
        z[:,9:12]=rnd(51,60)[:,None]+rng.normal(size=(n,3))*.55
        cam=rnd(-17,1)
        z[:,12:15]+=np.c_[cam,rnd(-1,21),cam]
        z[:,3:6]+=rng.normal(size=(n,3))*[6,4,6]+[9,-4,-6]
        z[:,0]+=rnd(-6,23)
        z[:,1]+=rnd(-10,6)
        z[:,2]+=rnd(-7,6)
        if kind==0:
            z[:,9:12]=rnd(38,53)[:,None]
        if kind==1:
            z[:,9:12]=rnd(12,55)[:,None]
        if kind==2:
            z[:,2]+=rnd(1,7);z[:,12:15]+=np.c_[rnd(-7,2),rnd(0,7),rnd(-7,2)]
        if kind in (0,1,2,3):
            add(h,z,s,0,1.9)
            continue
        if kind in (4,5,6):
            s+=np.c_[rnd(-30,-12),rnd(2,16)]
            z[:,12:15]+=np.c_[rnd(-12,3),rnd(3,14),rnd(-13,3)]
            z[:,2]+=rnd(1,18);z[:,3]+=rnd(4,21);z[:,5]+=rnd(-4,18)
            z[:,0]+=rnd(-22,1)
            if kind in (4,6):
                z[:,9:12]=rnd(4,55)[:,None]+rng.normal(size=(n,3))*3.
                z[:,9]+=rnd(-6,13)
            if kind==6:
                z[:,1]+=rnd(-13,47);z[:,0]+=rnd(-5,42)
                z[:,2]+=rnd(3,19)
                z[:,12:15]+=rng.normal(size=(n,3))*[22,15,17]
                z[:,16]=rnd(.3,.82)
        if kind in (7,8,9):
            z[:,0]+=rnd(5,30);z[:,1]-=rnd(24,79)
            z[:,2]=rnd(-31,11)
            z[:,3:6]-=rng.normal(size=(n,3))*6+[5,3,10]
            z[:,12:15]=np.c_[rnd(64,96),rnd(57,108),rnd(61,93)]
            z[:,16]=rnd(.38,.9)
            if kind==8:s+=np.c_[rnd(13,28),rnd(-12,1)]
            if kind==9:
                z[:,9:12]=rnd(4,55)[:,None]
                z[:,9]+=rnd(-8,10);z[:,11]+=rnd(-6,7)
                z[:,1]-=rnd(0,45)
                z[:,12:15]+=rng.normal(size=(n,3))*17
        add(h,z,s,1,2.)
    # Counterexamples: after genuine purchase, a wide range of offset images can still accompany a good pull.
    for mode in range(4):
        h=rng.choice(np.flatnonzero(ok&(c>12)),2600)
        z=x[h].copy();n=len(z)
        z[:,6:9]*=rng.uniform(.01,.9,(n,1));z[:,9:12]+=rng.uniform(-2.4,2.6,(n,1))
        z[:,:6]+=rng.normal(size=(n,6))*[10,7,4,5,5,5]
        s=rng.normal(size=(n,2))*[14,8]
        if mode==0:z[:,9:12]+=rng.uniform(0,30,(n,1))
        add(h,z,s,0,3.)
    mat,lab,wt,ids=[np.concatenate(k)for k in zip(*stack)]
    assert np.all(a['mask'][ids])
    return dict(x=mat,y=lab,wt=wt,ids=ids,group=a['e'][ids])
if __name__=='__main__':
    for sp,seed in [('train',4357),('val',4361)]:
        a=compose(sp,seed)
        put('ctx_'+sp,**a);emit(sp,len(a['ids']),np.bincount(a['y']))
