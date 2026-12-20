"""I2 trainable contact transition on fixed MLR+IFA representations. No device logic."""
from lab import *
from sight import bands
SEAT,TAKE,ORIGINAL,EMPTY,RETURN=range(5)
CATEGORIES=('seating','onset','sustain','retry','return')
def jac(q):
    q=np.asarray(q,dtype='d')
    x,r=fk(q)
    xx,rr=fk(q[:,None]+np.eye(6)[None]*1.e-5)
    dr=np.swapaxes(r,-1,-2)[:,None]@rr
    rv=.5*(dr-dr.transpose(0,1,3,2))[:,:,[2,0,1],[1,2,0]]
    return np.concatenate((xx-x[:,None],rv*100),-1).transpose(0,2,1)/1.e-5
def solve(j):
    # Damped local six-dimensional coordinate conversion, no projection on a command envelope.
    tr=j.transpose(0,2,1)
    return np.linalg.solve(tr@j+np.eye(6)*100,tr)
def relrot(a,b):
    d=a.transpose(0,2,1)@b
    return .5*(d-d.transpose(0,2,1))[:,[2,0,1],[1,2,0]]*100
def measurement(hist):
    q=hist[:,[0,3,5,6,7],:6].astype('d')
    p,R=fk(q)
    rot=R[:,-1]
    motion=p[:,-1:]-p[:,[0,2,3]]
    return p[:,-1],rot,motion,hist[:,:,6].astype(float)*1000.
def geom(p,rot,motion,w,view):
    # Scaling affects learning only. No widths, velocities or targets are clipped here.
    shift=(p-[210,207,24])/[22,26,17]
    att=np.c_[rot[:,:,0],rot[:,:,2]]-[-.96,0,0,.12,.78,-.58]
    speed=motion/np.array([[15,22,12],[6,8,5],[4,5,3]])
    im=view.reshape(-1,4,3)
    vc=(im-[0,15,8])/[11,12,8]
    d=w[:,[-1]]-w[:,[0,3,5,6]]
    u=w[:,[0,4,6,7]]
    rbf=np.exp(-.5*((u[:,:,None]-[4.,11.,18.,35.,55.])/[3,4.5,5.,8.,9.])**2)
    cadence=np.c_[(w-24)/26.,d/[35.,22.,15.,10.],rbf.reshape(len(p),-1)]
    return np.c_[shift,np.tanh(shift),att*3.5,speed.reshape(len(p),-1),vc.reshape(len(p),-1),cadence].astype('f')
def context(mem,t,block):
    # Recurrent inputs are the unmodified previous command memory and causal block history.
    tm=mem[:,1]*(t-mem[:,2])
    return torch.stack([mem[:,1],mem[:,0]*.5,mem[:,-4:].mean(1),mem[:,-12:].mean(1),
        mem[:,-32:].mean(1),torch.tanh(tm*2),torch.tanh(tm*.5),block],1)
def semantics(x):
    return torch.cat((x[:,1542:2054],x[:,2566:3078],x[:,3590:4102]),1)
def measure(x,view):
    hist=np.asarray(x[:,-56:],dtype='f').reshape(-1,8,7)
    return geom(*measurement(hist),view)
def as_tensor(x):return torch.as_tensor(x,dtype=torch.float32)
class Bridge(nn.Module):
    def __init__(self,geo,vision,mlr,drop=.12):
        super().__init__()
        self.register_buffer('center',torch.zeros(1536))
        self.register_buffer('scale',torch.ones(1536))
        self.register_buffer('vision',torch.tensor(float(vision)))
        self.register_buffer('mlr',torch.tensor(float(mlr)))
        self.feature=nn.Sequential(nn.Linear(1536,40),nn.LayerNorm(40),nn.SiLU(),nn.Dropout(drop))
        self.sensors=nn.Sequential(nn.Linear(geo+8,96),nn.LayerNorm(96),nn.SiLU(),
              nn.Linear(96,80),nn.SiLU())
        self.fusion=nn.Sequential(nn.Linear(120,96),nn.SiLU(),nn.Dropout(drop),
            nn.Linear(96,64),nn.SiLU())
        self.phase=nn.Linear(64,5)
        self.motion=nn.Linear(64,5*6)
        self.local=nn.Linear(geo+8,6)
        nn.init.zeros_(self.local.weight);nn.init.zeros_(self.local.bias)
        nn.init.zeros_(self.motion.bias)
        self.align=nn.Linear(64,3)
    def forward(self,geo,sem,con):
        g=torch.cat((geo[:,:21],geo[:,21:33]*self.vision,geo[:,33:],con),1)
        z=self.feature(torch.tanh((sem-self.center)/self.scale))
        h=self.fusion(torch.cat([self.sensors(torch.asinh(g)),z*self.mlr],1))
        logits=self.phase(h)
        experts=self.motion(h).view(-1,5,6)+self.local(torch.asinh(g))[:,None,:]
        return logits,experts,self.align(h)
def decision(prob,delta,q,su,Jinv):
    # Mixture of local contact proposals and the original arm policy.
    v=np.einsum('ij,ijk->ik',prob,delta)-prob[:,ORIGINAL,None]*delta[:,ORIGINAL]
    return q+np.einsum('ijk,ik->ij',Jinv,v)+prob[:,ORIGINAL,None]*(su-q)
def network(ck):
    m=Bridge(**ck['spec'])
    m.load_state_dict(ck['params'],strict=True)
    return m.eval().requires_grad_(False)
