"""Only same-split masks and actual future demonstrated poses are used. Miss labels are synthetic."""
from heads4 import *
def radius(v):return np.linalg.norm(v,axis=1)
def sample(d,a,version,seed=4301,reps=14,cues=False):
    rng=np.random.default_rng(seed)
    clean=a['clean'];k=a['offset'];pk=a['relative_peak']
    assert version in ('clone','visual','return','focus')
    mode={'clone':0.,'visual':.70,'return':1.,'focus':1.}[version]
    rows=[]
    def select(mask,rep=1):return np.tile(np.flatnonzero(clean&mask),rep)
    def uni(low,high):return rng.uniform(low,high,n)
    def noise(width,c=None):return rng.normal(size=(n,c) if c else n)*width
    def base(i):
        xx=d['x'][i].copy()
        return xx,a['goal'][i],a['future'][i].copy()
    def add(x,y,age,closed,mix,close,release,w,source):
        z=np.zeros((len(x),106 if cues else 104),'f')
        z[:,:88]=x;z[:,88]=age;z[:,89:95]=y;z[:,95]=closed;z[:,96]=mix;z[:,97]=close;z[:,98]=release
        z[:,99:103]=w;z[:,103]=source
        if cues:
            z[:,104]=(d['route'][i]-3)/2.
            z[:,105]=(d['goal'][i]==1)
        rows.append(z)
    def corrupt(x,drop=.18):
        x[:,52:]+=noise(.20,36)
        x[uni(0,1)<drop,52:]=0
        x[:,43:49]+=noise([2.5,2.5,3.,1.,1.,1.],6)
        x[:,49:52]+=noise([2.,1.5,1.],3)
        x[uni(0,1)<drop,49:52]=np.array([2.,11.,2.])
        x[:,6:12]+=noise([3.,3.,3.,1.4,1.4,1.5],6)
        x[:,12:16]+=noise([2.,2.,3.,3.],4)
    def perturb(x,shift):
        # Near the illustrated grasp the apparent displacement in pixels per mm is stronger.
        factor=1./(1.+np.maximum(x[:,2],0)/127.)
        hand=shift[:,[1,0]]*factor[:,None]*rng.uniform(.78,1.25,(n,1))
        hand+=noise([1.7,1.3],2)
        cam=x[:,21]>0
        for j in [17,23]:x[cam,j:j+2]+=hand[cam]
        scale=np.exp(-shift[:,2]*.003)
        x[:,19:21]*=scale[:,None];x[:,21]*=scale**2
        x[:,25:35]*=np.exp(-radius(hand)/22.)[:,None]
        x[:,25:35]+=noise(.06,10)
        x[:,:6]+=shift
    def width(x):
        u=uni(53,64)
        pick=uni(0,1)<.72
        x[pick,35:43]=u[pick,None]+noise(.25,8)[pick]
    def reach(x,g,f,desc,perturbation,factor):
        # Training supervision only: use the successful pose in the same demonstration.
        # The network does not receive the future pose or these weights.
        v=g-x[:,:6]
        align=np.exp(-.5*(radius(v[:,:2])/27.)**2)
        near=np.exp(-.5*(radius(v[:,:2])/14.)**2)
        z=x[:,2]-g[:,2]
        high=1./(1.+np.exp(-(z-55.)/15.))
        clear=(56.-z)*.090
        settle=-.105*z-.08
        dz=(1.-align)*clear+align*(.38*f[:,2]+.62*settle)
        orient=g[:,3:]-x[:,3:6]
        vy=.112*v[:,:2]
        assist=.24*near[:,None]+.12*high[:,None]
        y=f.copy()
        y[:,:2]=(1.-assist)*vy+assist*f[:,:2]
        y[:,2]=dz
        y[:,3:]=orient*.076+.27*f[:,3:]
        tgt=(1.-factor)*f+factor*y
        if factor:
            tgt[:,:2]+=((factor-1.)*.01)*v[:,:2]
            if version=='focus':
                tgt[:,:2]*=1.14
                tgt[:,2]+=(1.-align)*1.5
        # Preserve the original natural transfer on the way up, augmented with proximity to its own path.
        climb=f-perturbation*np.array([.08,.08,.08,.05,.05,.05])
        return desc[:,None]*tgt+(1.-desc[:,None])*climb
    # Open branch: transfer through approach, and sparse training on already centred grasps.
    for sub in range(3):
        if sub==0:i=select(k<=3,3)
        elif sub==1:i=select((k>=-8)&(k<=6),reps)
        else:i=select((k<=4)&(pk>=-14),reps if mode else 4)
        n=len(i);x,g,f=base(i);shift=np.zeros_like(g)
        close=(k[i]>=0).astype(float)
        centered=(k[i]>=-4)&(k[i]<=5)
        if sub==2 and mode:
            theta=uni(0,2*np.pi);rho=uni(5.,90.)
            shift[:,:2]=rho[:,None]*np.c_[np.cos(theta),np.sin(theta)]
            shift[:,2]=noise(14)
            shift[:,3:]=noise([9.,11.,17.],3)
            perturb(x,shift)
            close*=np.exp(-.5*(rho/12.)**2)
            width(x)
            corrupt(x,.52)
        elif sub>0:
            width(x);corrupt(x)
            x[:,17:19]+=noise(1.2,2)
        elif mode:
            mask=uni(0,1)<.55
            x[mask,35:43]=np.minimum(x[mask,35:43],uni(53,63)[mask,None])
            corrupt(x,.09)
        desc=1./(1.+np.exp(-np.clip((pk[i]+4.)/2.9,-35.,35.)))
        if sub==2 and mode:desc[:]=1.
        y=reach(x,g,f,desc,shift,mode)
        wt=np.ones((n,4))
        wt[:,0]=1. if sub==0 else .65 if sub==1 else .72
        wt[:,1]=np.where(centered,1.75,.35)
        wt[:,2:]=0
        add(x,y,0,0,0,close,0,wt,sub)
    if mode:
        # Hard mismatches: move only the virtual wrist patch, only the gripper pose, or both.
        i=select((k>=-3)&(k<=6),reps*2);n=len(i);x,g,f=base(i)
        theta=uni(-np.pi,np.pi);rho=uni(23.,63.)
        h=np.c_[rho*np.cos(theta),rho*np.sin(theta)]
        shift=np.zeros_like(g)
        shift[:,:2]=h
        pos=uni(0,1)<.74
        shift[~pos]=0
        perturb(x,shift)
        for j in (17,23):x[~pos,j:j+2]+=h[~pos,::-1]
        # Also broaden wrist appearance and grip widths in the negatives.
        width(x);corrupt(x,.33)
        x[:,25:35]*=uni(.1,.9)[:,None]
        x[:,49:51]=rng.normal([5.,8.],[2.3,2.],(n,2))
        y=reach(x,g,f,np.ones(n),shift,mode)
        wt=np.zeros((n,4));wt[:,0]=pos*.64;wt[:,1]=1.85
        add(x,y,0,0,0,0,0,wt,3)
        # Release transient: low speed rather than large downward or lateral action while unloading.
        # These are demonstration rows resampled in time, not new interactions.
        rel=d['idx']-a['events'][d['ep'].astype(int),1]
        i=select((rel<10)&(pk<0),reps*2);n=len(i);x,g,f=base(i)
        shift=noise([12,18,12,9,10,9],6);x[:,:6]+=shift
        rest=uni(4.,50.);x[:,35:43]=rest[:,None]+noise(1.,8)
        x[:,6:12]*=uni(.05,1.)[:,None];corrupt(x)
        y=.10*f
        wt=np.zeros((n,4));wt[:,0]=1.3;wt[:,1]=.5
        add(x,y,0,0,0,0,0,wt,4)
    # Closed branch: learn actual grip/initial lift and the smooth return to the parent for carry.
    for sub in (0,1):
        i=select((k>=0)&((k<36)if sub else True),reps if sub else 4)
        n=len(i);x,g,f=base(i)
        age=np.maximum(a['elapsed'][i],0)
        if sub:
            corrupt(x)
            age=np.maximum(age+noise(.04),0.)
            tight=(k[i]>5)&(uni(0,1)<.6)
            x[tight,35:43]=rng.uniform(31.8,36.6,(n,1))[tight]+noise(.22,8)[tight]
        # Interpolate out of the new expert as the object leaves the grasping plane.
        mix=1./(1.+np.exp(-np.clip((k[i]-25.)/2.4,-30.,30.)))
        y=f.copy()
        wt=np.zeros((n,4));wt[:,0]=(1.-mix)+.08;wt[:,2]=1.;wt[:,3]=1.2
        add(x,y,age,1,mix,0,0,wt,5+sub)
    if mode:
        # Train positive grasp evidence independent of motion speed and actuator delay.
        i=select((k>=4)&(k<24),reps);n=len(i);x,g,f=base(i)
        age=uni(.08,1.58);load=uni(32.,37.)
        x[:,35:43]=load[:,None]+noise(.18,8)
        x[:,6:12]*=uni(.01,.9)[:,None]
        corrupt(x,.35)
        wt=np.zeros((n,4));wt[:,3]=1.5
        add(x,f,age,1,0,0,0,wt,7)
        # Artificial unloaded close followed by realignment, made only from this split.
        i=select((k>=-4)&(k<18),reps);n=len(i);x,g,f=base(i)
        shift=np.zeros_like(g);theta=uni(-np.pi,np.pi);rho=uni(10.,80.)
        shift[:,:2]=np.c_[np.cos(theta),np.sin(theta)]*rho[:,None]
        shift[:,2]=noise(13);shift[:,3:]=noise([9.,11.,15.],3)
        perturb(x,shift);corrupt(x,.6)
        x[:,6:12]*=uni(.02,.35)[:,None]
        age=uni(.05,1.8)
        history=age[:,None]-(7.-np.arange(8)[None])/30.
        done=uni(.16,.54)
        w=uni(29.72,30.32)[:,None]+noise(.12,8)
        x[:,35:43]=w+uni(23.,36.)[:,None]*np.minimum(1.,np.maximum(0.,1.-history/done[:,None]))
        evidence=1./(1.+np.exp(-np.clip((age-done-.088)/.022,-24.,24.)))
        y=.32*reach(x,g,f,np.ones(n),shift,1.)*evidence[:,None]
        wt=np.ones((n,4));wt[:,1]=0;wt[:,3]=1.7
        add(x,y,age,1,0.,0,evidence,wt,8)
        # A re-opening attempt should seek the object without closing on the old offset.
        x2=x.copy()
        x2[:,35:43]=uni(30.,55.)[:,None]+noise(.3,8)
        y2=reach(x,g,f,np.ones(n),shift,1.)
        wt[:,0]=.75;wt[:,1]=1.;wt[:,2:]=0.
        add(x2,y2,0,0,0,0,0,wt,9)
    out=np.concatenate(rows)
    assert np.isfinite(out).all()
    return out
