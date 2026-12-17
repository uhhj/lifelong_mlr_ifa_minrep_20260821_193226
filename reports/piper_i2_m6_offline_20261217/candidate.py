"""Offline only. Register rotated wrist views independently of arm interpolation."""
from i2_m5 import *
def registration(bank,q,views):
    ref=observed(views)[1]
    si=cv2.SIFT_create(contrastThreshold=.015)
    def points(a):
        mask=np.zeros_like(a);mask[:108,:]=255
        k,d=si.detectAndCompute(a,mask)
        return np.float32([p.pt for p in k]),d
    kb,b=points(ref)
    matches=[]
    for j in np.argsort(np.linalg.norm(bank['poses']-q[:6],axis=1))[:7]:
        ka,a=points(bank['refs'][j,1])
        if a is None or b is None or len(b)<2:continue
        pairs=[(r.queryIdx,r.trainIdx)for r,s in cv2.BFMatcher().knnMatch(a,b,k=2)if r.distance<.82*s.distance]
        if len(pairs)<3:continue
        i,l=np.array(pairs).T
        mat,ids=cv2.estimateAffinePartial2D(ka[i],kb[l],ransacReprojThreshold=2.2)
        if mat is None:continue
        angle=np.rad2deg(np.arctan2(mat[1,0],mat[0,0]))
        dx,dy=mat@[96,72,1]-[96,72]
        matches.append([dx,dy,angle,ids.sum()])
    return np.median(matches,axis=0) if matches else np.zeros(4)

class Adapt(Correction):
    def __init__(self,bank,q,views):
        super().__init__(bank,q,views)
        self.aff=registration(bank,q,views)
        u,v,theta,n=self.aff
        arm,scene,h,sa,sh=self.initial
        # Use a two-camera cue. Horizontal offset and roll add evidence even
        # if a narrow template cannot find the correct peak after rotation.
        size=np.linalg.norm([u,v,np.deg2rad(theta)*95])
        agreement=max(0.,-np.sign(v)*(arm-scene))*v*v/(v*v+100.)
        evidence=sa*size*agreement/32.*(n/(n+3))
        self.bias=1-(1-self.bias)/(1+evidence**4)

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
        base=np.c_[(.22+.105*b)*dx,(.055+.054*b)*dr*100.]
        projected=err+base@J
        step=-projected@np.linalg.solve(J.T@J+2*np.eye(2),J.T)
        gain=(.20+.29*b)*hit[2]**2*local
        cmd=strength*(base+gain*step)
        cmd[:,3:]/=100.
        # Interpolate the differential, not the absolute M4 trajectory.
        adj=cmd+(1-frac[:,None])*(self.tail-cmd[:1])
        self.tail=adj[-1].copy()
        move=raw-x+adj[:,:3]
        newrot=rr@R.from_rotvec(adj[:,3:]).as_matrix()
        rel=np.c_[move@r,R.from_matrix(r.T@newrot).as_rotvec()]
        return np.c_[solve(q[:6],rel),p[:,6]]
