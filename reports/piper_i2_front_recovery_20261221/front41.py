"""Coordinates and observations for a learned correction to the E15 prefix."""
from common41 import *
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(S))
from i1_eef_ik import fk
def pose(q):
    p,r=fk(np.asarray(q,float)[:,:6])
    return np.c_[p,100*Rotation.from_matrix(r@np.diag([-1.,1.,-1.])).as_rotvec()]
def describe(h):
    p=pose(h[:,[0,4,7],:6].reshape(-1,6)).reshape(-1,3,6)
    return p[:,2],p[:,2,:3]-p[:,0,:3],1000*h[:,[0,4,7],6]
def photo(a):
    # Wrist: corner, estimated shaft centre, elbow slope, appearance and mass.
    # Overhead: exposed interior plus colour contrasts along the drawer front.
    return np.c_[a[:,:7],a[:,9:13].mean(1)]
def vector(p,v,w,im):
    return np.c_[p,v,w,photo(im)].astype(np.float32)
def servo(x):
    p=x[:,:6]
    w=x[:,9:12]
    b=x[:,12:]
    return np.c_[(p-[210,205,22,72,-12,15])/[27,34,18,26,22,25],x[:,6:9]/[15,15,10],
      (w-38)/23,(w[:,2]-w[:,0])/18,
      (b-[110,69,106,.12,.77,12,5,32])/[21,18,20,.20,.16,8,7,28]].astype('f')
def phase(span,y,v,w,opt):
    # Compact representation at the same width and eight-frame history as cal1.
    return np.c_[(span-115)/34,(y-92)/27,v[:,0]/15,v[:,1]/8,v[:,2]/4,v[:,3]/3,
        (w[:,2]-13)/6,(w[:,0]-w[:,2])/10,(w[:,1]-w[:,2])/7,
        (opt[:,6]-9)/6,(opt[:,7]-33)/9,(opt[:,9:14]-34)/24,
        (opt[:,16+2:16+7]-120)/60].astype('f')
def first(sp):
    a=data('demo_'+sp);v=data('visual_'+sp)['pt']
    x=vector(*describe(a['h']),v)
    return a,v,x
def fit_jac(a,vis,x):
    # Cross-frame secants for the local image interaction matrix. Robust fit with all 50 demonstrations.
    ds=[];du=[]
    for k in (2,5,8):
        j=np.arange(k,len(x));m=(a['c'][j]<=1)&(a['c'][j]>=-28)&(a['j'][j]-a['j'][j-k]==k)
        m&=(vis[j,4]>.65)&(vis[j-k,4]>.65)&a['mask'][j]&a['mask'][j-k]
        j=j[m]
        ds.append(x[j,:6]-x[j-k,:6]);du.append(vis[j,:3]-vis[j-k,:3])
    d=np.vstack(ds);u=np.vstack(du)
    A=np.linalg.lstsq(d,u,rcond=None)[0]
    for i in range(10):
        t=np.sqrt(1/(1+((d@A-u)**2).sum(1)/6))[:,None]
        A=np.linalg.lstsq(d*t,u*t,rcond=None)[0]
    return A
def fit_data(sp,seed):
    a,v,x=first(sp)
    if sp=='train':
        A=fit_jac(a,v,x);put('projection',A=A)
    else:A=data('projection')['A']
    j=a['j'];r=a['r'];c=a['c'];mask=a['mask'];w=x[:,11]
    rng=np.random.default_rng(seed)
    st=np.load(C/'state.npy',mmap_mode='r')
    pos=pose(st[:,:6])
    gaps=np.r_[0,np.cumsum(np.load(C/'gap_after.npy'))]
    holes=np.r_[0,np.cumsum(~np.load(C/'gripper_valid.npy').astype(bool))]
    k=j+3
    valid=mask&(r<=7)&(k<a['stop'])&(gaps[j]==gaps[k])&(holes[k+1]==holes[j])
    # Fit near-contact geometry relative to training-only landmarks.
    dest=pos[k]-x[:,:6]
    base=np.flatnonzero(valid)
    near=np.flatnonzero(valid&(c>=-35)&(c<=3)&(w>40)&(v[:,4]>.63))
    at=np.flatnonzero(valid&(c>=-10)&(c<=3)&(w>40)&(v[:,4]>.63))
    rear=np.flatnonzero(valid&(c>13)&(r<=0))
    jseat=j-a['seat']
    ref=pos[jseat]
    stacks=[]
    def append(ix,y,t,goal,weight):
        stacks.append((ix.copy(),y.astype('f'),np.broadcast_to(t,len(ix)).copy(),goal.astype('f'),np.broadcast_to(weight,len(ix)).copy()))
    # Healthy trajectories and real-grasp disturbances retain the parent readout.
    append(base,x[base],0,dest[base],1.)
    for m in range(4):
        i=base.copy();z=x[i].copy();z[:,:6]+=rng.normal(size=(len(i),6))*[4,4,2,4,2,3]
        z[:,12:15]+=rng.normal(size=(len(i),3))*[2.,3.,2.]
        z[:,6:9]*=rng.uniform(.15,1.2,(len(i),1))
        z[:,9:12]+=rng.uniform(-1.7,1.7,(len(i),1))
        append(i,z,0,dest[i],1.)
    def rnd(a,b):return rng.uniform(a,b,len(i))
    for m in range(8):
        i=rng.choice(near,size=2600)
        n=len(i);z=x[i].copy()
        off=rng.normal(size=(n,6))*[9,9,3.5,5.,4.,5.]
        # Four simulated approach errors: descending alongside the bar, pose drift,
        # arriving too high and off-axis, or a failed close and its reopening.
        if m in (0,1,2,6,7):
            off[:,0]+=rnd(0,25)
            off[:,1]-=rnd(5,38)
            off[:,2]=rnd(-50,-14) if m!=2 else rnd(-23,-9)
            off[:,5]-=rnd(4,23)
            if m in (6,7):
                off[:,1]-=rnd(5,50);off[:,0]+=rnd(0,33)
            if m==7:off[:,5]-=rnd(2,24)
        elif m==3:
            off[:,0]+=rnd(-17,20);off[:,1]+=rnd(-23,16);off[:,2]=rnd(-18,2)
            off[:,3:6]+=rng.normal(size=(n,3))*10
        else:
            off[:,0]+=rnd(-14,10);off[:,1]+=rnd(-13,15)
            off[:,2]=rnd(-3,18)
            off[:,3]+=rnd(8,28)
            off[:,5]+=rnd(-4,16)
        z[:,:6]+=off
        z[:,6:9]=z[:,6:9]*rnd(.03,.83)[:,None]+rng.normal(size=(n,3))*[2.,2.5,1.4]
        z[:,9:12]=rnd(49,60)[:,None]+rng.normal(size=(n,3))*.46
        vis=off@A
        shift=rng.normal(size=(n,2))*[6,6]
        if m in (4,5):
            shift[:,0]-=rnd(5,21);shift[:,1]+=rnd(13,30)
        if m==1:shift[:,0]+=rnd(2,21)
        vis+=shift[:,[0,1,0]]
        z[:,12:15]+=vis
        z[:,15:18]+=rng.normal(size=(n,3))*[.08,.07,1.8]
        if m in (6,7):
            # Include obscured wrist views, and empty close/partial opening sequences while the drawer is shut.
            z[:,12:15]=rnd(58,127)[:,None]+rng.normal(size=(n,3))*[15,21,15]
            z[:,16]=rnd(.32,.82)
            z[:,17]=rnd(2,17)
            z[:,18]=rnd(.02,4);z[:,19]=rnd(1,21)
            if m==7:
                z[:,9]=rnd(4,56);z[:,10]=rnd(4,45);z[:,11]=rnd(4,52)
        # Supervision is a local waypoint, not a runtime Cartesian bound.
        qref=ref[i]
        ex=z[:,12]-x[i,12];ey=z[:,13]-x[i,13]
        err=qref-z[:,:6]
        low=z[:,2]-qref[:,2]
        relief=1/(1+np.exp((low+12)/3.))
        goal=(pos[j[i]+3]-z[:,:6])*np.array([.10,.115,.13,.055,.045,.065])
        goal[:,0]=-.062*off[:,0]-.086*ey+.22*dest[i,0]
        goal[:,1]=(.54*dest[i,1]-.048*off[:,1]-.09*ex)*(1.-relief)-1.12*relief
        goal[:,2]=(.44*dest[i,2]-.12*off[:,2])*(1.-relief)+(.115*err[:,2]+1.0)*relief
        if m in (6,7):
            goal[:,2]=.098*err[:,2]+1.25;goal[:,1]=-.75+.02*dest[i,1]
            goal[:,0]=.038*err[:,0]
        if m in (4,5):goal[:,2]=.42*dest[i,2]+.07*err[:,2]+.85
        # Train for smooth Cartesian realignment including coupling of camera X to wrist elevation.
        goal=5.5*np.tanh(goal/5.5)
        append(i,z,1,goal,1.)
    # Hard positive contexts for slower-but-successful arrivals and seated holds.
    for m in range(7):
        i=at if m<4 else rear
        z=x[i].copy()
        z[:,0]+=rnd(-4,17);z[:,1]+=rnd(-7,5);z[:,2]+=rnd(-4,5)
        z[:,3]+=rnd(-4,15);z[:,4]+=rnd(-5,4)
        z[:,5]+=rnd(-9,4)
        z[:,6:9]*=rnd(.04,.67)[:,None]
        z[:,9:12]+=rnd(-1.7,1.7)[:,None]
        ex=rnd(-13,4)
        z[:,12:15]+=np.c_[ex,rnd(-5,17),ex]
        append(i,z,0,dest[i],1.)
    ids,b,label,act,wt=[np.concatenate(col)for col in zip(*stacks)]
    assert np.all(valid[ids])
    return dict(inputs=servo(b),labels=label.astype('int64'),acts=act,idx=ids,wt=wt.astype('f'),group=a['e'][ids])
if __name__=='__main__':
    for k,seed in [('train',4131),('val',4132)]:
        a=fit_data(k,seed)
        put('front_'+k,**a)
        emit(k,np.bincount(a['labels']),len(np.unique(a['group'])))
