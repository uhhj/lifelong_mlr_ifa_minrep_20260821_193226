"""Fourth-stage readout. Base arm, learned gripper events and temporal encoder stay frozen."""
from features4 import *
class Pick(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.register_buffer('scale',torch.tensor([7.,7.,9.,3.5,3.5,3.5]))
        self.register_buffer('origin',torch.tensor([230.,-30.,20.,-10.,-8.,0.]))
        self.register_buffer('units',torch.tensor([45.,55.,65.,25.,26.,24.]))
        self.register_buffer('vel',torch.tensor([24.,28.,35.,10.,12.,9.]))
        self.register_buffer('contact',torch.tensor([112.,120.,43.,44.,1650.,.84]))
        self.register_buffer('eye',torch.tensor([23.,19.,18.,18.,750.,.32]))
        self.register_buffer('locations',torch.tensor([30.,34.,55.]))
        self.register_buffer('bw',torch.tensor([.88,2.8,7.]))
        self.register_buffer('jaw',torch.tensor([0.,10.,2.]))
        p,q=self.features(torch.zeros(2,88),torch.zeros(2,1))
        def head(n,h,m):
            return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),
               nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,m))
        self.reach=head(p.shape[1],width,6)
        self.lift=head(q.shape[1],width,7)
        self.grasp=head(p.shape[1],96,1)
        self.recover=head(q.shape[1],96,1)
    def features(self,x,age):
        pos=(x[:,:6]-self.origin)/self.units
        vel=x[:,6:12]/self.vel
        g=(x[:,12:14]-x[:,:2])/35.
        g2=(x[:,14:16]-x[:,:2])/35.
        cam=(x[:,17:23]-self.contact)/self.eye
        mid=(x[:,23:25]+.5*x[:,19:21]-self.contact[:2])/self.eye[:2]
        occ=x[:,25:35]-.32
        w=x[:,35:43]
        dist=w[:,-1:]-w[:,[0,3,5,6]]
        basis=torch.exp(-.5*((w[:,[0,4,6,7],None]-self.locations)/self.bw)**2)
        raw=(x[:,49:52]-self.jaw)/8.
        temporal=torch.tanh(x[:,52:88]*.72)*.32
        hints=torch.tanh(x[:,43:49]/self.scale)*.35
        high=torch.cat([pos,torch.tanh(pos),vel,torch.tanh(g),g,g2*.45,x[:,16:17]*.3,torch.exp(-g**2),
              cam,torch.tanh(cam[:,:2]),torch.exp(-.5*(cam[:,:2]*1.65)**2),mid,occ,raw,hints,temporal],1)
        grip=torch.cat([(w-45.)/20.,dist/22.],1)
        openfeat=torch.cat([high,grip*.55],1)
        post=torch.cat([high*.58,grip,basis.flatten(1),torch.tanh(age*3.),torch.exp(-age*7.),torch.tanh((age-.40)*3.)],1)
        return openfeat,post
    def forward(self,x,age):
        a,b=self.features(x,age)
        r=self.reach(a)*self.scale
        z=self.lift(b)
        return torch.cat([r,z[:,:6]*self.scale,z[:,6:7],self.grasp(a),self.recover(b)],1)
def restore(name):
    obj=load(D/(name+'.pt'))
    m=Pick()
    m.load_state_dict(obj['weights'],strict=True)
    return m.eval().requires_grad_(False)
def make_model():
    return Pick().cuda()
def run_logits(m,x,age):
    with torch.no_grad():
        t=next(m.parameters()).device
        z=m(torch.as_tensor(x,dtype=torch.float32,device=t),torch.as_tensor(age,dtype=torch.float32,device=t).reshape(-1,1))
        return array(z)
def evaluate_episode(m,d,i,forced=None):
    # Chronological history using the new prediction itself. Only a deliberate diagnostic may seed a miss.
    x=d['x'][i];sec=d['time'][i].astype(float);n=len(i)
    before=d['goal'][i].copy()
    active=d['active'][i]
    result=before.copy()
    dt=np.zeros(n);state=np.zeros(n,bool)
    ix=np.flatnonzero(active)
    before_arm=d['base'][i]
    prob=np.zeros((n,3));out=before_arm.copy()
    if len(ix)==0:return dict(axes=out,code=result,post=state,probs=prob,age=dt)
    # Evaluate open proposals at once. Each run of held proposals uses only time since its own prior close.
    preds=run_logits(m,x,np.zeros(n))
    k=0;closed=False
    while k<n:
        if not active[k]:
            closed=False;k+=1;continue
        if not closed:
            op=(preds[k,13]>0) if forced is None or k>forced else (k==forced)
            result[k]=1 if op else 2
            if op:
                closed=True;start=k
                en=k+1
                while en<n and active[en]:en+=1
                if en>k+1:preds[k+1:en,6:13]=run_logits(m,x[k+1:en],sec[k+1:en]-sec[k])[:,6:13]
                if en>k+1:preds[k+1:en,14]=run_logits(m,x[k+1:en],sec[k+1:en]-sec[k])[:,14]
        else:
            state[k]=True;dt[k]=sec[k]-sec[start]
            rel=preds[k,14]>0
            result[k]=2 if rel else 1
            if rel:closed=False
        k+=1
    prob[ix]=torch.sigmoid(torch.from_numpy(preds[ix,12:15])).numpy()
    # The proposal and mixing coefficient come from the learned readouts. No clipping or timed handoff.
    closed=state[ix]
    v=np.where(closed[:,None],preds[ix,6:12],preds[ix,:6])
    u=decode(d['q'][i][ix],v)
    mix=(prob[ix,0]*closed)[:,None]
    out[ix]=(1.-mix)*u+mix*before_arm[ix]
    assert np.isfinite(out).all()
    return dict(axes=out,code=result,post=state,probs=prob,age=dt)
def infer(m,d,forced=None):
    rows=[evaluate_episode(m,d,i,forced)for i in phase_episodes(d['ep'])]
    u={k:np.concatenate([z[k]for z in rows])for k in rows[0]}
    b=~d['active']; assert np.array_equal(u['code'][b],d['goal'][b])and np.array_equal(u['axes'][b],d['base'][b])
    return u
