from alignment import *
from scipy.spatial.transform import Rotation as R
def angle(a,b):
    return np.linalg.norm(R.from_matrix(a.swapaxes(-1,-2)@b).as_rotvec(),axis=-1)*180/np.pi

def rod(base,im):
    return np.array(match(base,gray(im),(78,45,122,92),42,52))
def estimate_motion(marks,base):
    # Local visual interaction matrix from within-demo differences. Nominal
    # axes have different scales, with angles expressed as arc length at 100 mm.
    data=[]
    for m in marks:
        ii=m['close']+np.arange(-16,5,2)
        x,r=fk(state[ii,:6].astype(float))
        a=np.c_[x,100*R.from_matrix(r[8].T@r).as_rotvec()]
        v=np.array([rod(base,images[i,1]) for i in ii])
        for j in range(4,len(ii)):
            data.append([*(a[j]-a[j-4]),*(v[j,:2]-v[j-4,:2]),v[j,2]*v[j-4,2]])
    return np.array(data)
def fit(D):
    A,B=D[:,:6],D[:,6:8]
    w=D[:,8]**4
    for _ in range(4):
        J=np.linalg.solve(A.T@(w[:,None]*A)+25*np.eye(6),A.T@(w[:,None]*B))
        w=D[:,8]**4/(1+np.sum((B-A@J)**2,axis=1)/36)
    return J
def build():
    assert len(train)==50
    starts,refs=anchor()
    ix=np.array([m['close'] for m in train])
    base=np.median([gray(images[i,1]) for i in ix],axis=0).astype('uint8')
    vel=estimate_motion(train,base)
    J=fit(vel)
    paths=[]
    for m in train:
        ids=np.arange(m['start'],m['close']+1)
        q=state[ids,:6].astype(float)
        x,r=fk(q)
        # Interpolate demo progress by the smoothed approach ordinate.
        y=np.maximum.accumulate(x[:,1])
        ys=np.linspace(0,1,41)
        paths.append(np.stack([np.interp(y[0]+ys*(y[-1]-y[0]),y,a) for a in q.T],axis=1))
    np.savez(root/'bank.npz',poses=starts,refs=refs,paths=paths,base=base,J=J,
             center=np.median([rod(base,images[i,1])[:2] for i in ix],axis=0))
    def validation(split):
        D=estimate_motion([m for m in marks if m['split']==split],base)
        y=D[:,6:8]
        pred=D[:,:6]@J
        return [field(np.median(np.linalg.norm(x,axis=1)))for x in (y,pred-y)]
    scores=[field(J),validation('val'),validation('test')]
    dump('jacobian.json',scores)
    return scores

class Correction:
    def __init__(self,bank,q,views):
        self.bank=bank
        self.initial=estimate((bank['poses'],bank['refs']),q,views)
        arm,scene,handle,sa,sh=self.initial
        # Continuous agreement across the two cameras. A changed object alone
        # is not evidence of a different arm pose.
        drift=max(0.,-(arm-scene)*handle)*sa*sh/55.
        self.bias=drift**4/(1+drift**4)
        diff=np.rad2deg(bank['poses']-q[:6])
        w=np.exp(-.5*((diff/[5,5,5,6,6,7])**2).sum(1))
        self.path=np.einsum('i,ijk->jk',w/w.sum(),bank['paths'])
        self.xyz,_=fk(self.path)
        self.retry=0.
        self.obs=np.zeros(2)
        self.closed=False
        self.urgency=0.
        self.last=None
        self.tail=np.zeros(6)
        self.resid=None

    def acknowledge(self,goal):
        # Feed back only the actual dispatch edge, including a skipped offset.
        if goal==5 and not self.closed:
            self.last=self.resid.copy()
        if goal==55 and self.closed:
            self.retry=self.miss
            self.obs=self.last.copy()
        self.closed=goal==5

    def plan(self,q,p,im,kind,phase,retry=True,view=True):
        # Causal state only: the image and contact evidence of this query.
        x,r=fk(q[:6])
        hit=rod(self.bank['base'],im)
        residual=hit[:2]-self.bank['center']
        self.miss=kind[2]
        self.resid=residual
        # Blend toward the measured training path, with the M4 jaw untouched.
        active=(phase[0]+phase[1])*kind[0]
        a=self.bias*float(view)
        b=self.retry*float(retry)
        strength=(1.-(1.-a)*(1.-b))*active
        self.urgency=strength
        if not strength and not self.tail.any():return p
        frac=np.arange(1,len(p)+1)/8.
        # Use the nominal M4 approach distance, never time-index a demonstration.
        raw,rr=fk(p[:,:6])
        prog=np.interp(raw[:,1],self.xyz[:,1],np.arange(len(self.path)))
        refq=np.column_stack([np.interp(prog,np.arange(len(path)),path) for path in self.path.T])
        ref,rot=fk(refq)
        dx=ref-raw
        dx[:,1]=(self.xyz[-1,1]-raw[:,1])*np.exp(-((raw[:,1]-200)/23)**2)*.36
        dr=R.from_matrix(rr.swapaxes(-1,-2)@rot).as_rotvec()
        # Damped inverse image motion compensates the last missed rod location.
        J=self.bank['J']
        err=.55*b*self.obs+(1.-.55*b)*residual
        # The image Jacobian is local to closing. Reduce its influence far
        # from the rod. Project the motion left after the pose correction.
        local=np.exp(-((x[1]-self.xyz[-1,1])/38.)**2)
        base=np.c_[.22*dx,.055*dr*100.]
        projected=err+base@J
        step=-projected@np.linalg.solve(J.T@J+2*np.eye(2),J.T)
        gain=(.20+.16*b)*hit[2]**2*local
        cmd=strength*(base+gain*step)
        cmd[:,3:]/=100.
        # Interpolate the differential, not the absolute M4 trajectory.
        adj=cmd+(1-frac[:,None])*(self.tail-cmd[:1])
        self.tail=adj[-1].copy()
        move=raw-x+adj[:,:3]
        newrot=rr@R.from_rotvec(adj[:,3:]).as_matrix()
        rel=np.c_[move@r,R.from_matrix(r.T@newrot).as_rotvec()]
        return np.c_[solve(q[:6],rel),p[:,6]]
if __name__=='__main__':print(json.dumps(build()))
