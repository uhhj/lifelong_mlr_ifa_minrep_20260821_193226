"""A23 additive close evidence. Both original alternatives and command mapping are kept."""
from common_stage import *
def vector(x,f):
    # Observation only: current and historic wrist pixels, endpoint state and visual tokens.
    q=x[...,-56:].reshape(-1,8,7)
    geo=torch.cat([f[:,:21],f[:,25:26],q[:,-1],q[:,-1]-q[:,0],q[:,-1]-q[:,-3]],1)
    roi=x[:,:1536]
    wrist=x[:,2566:3078]
    delta=x[:,3590:4102]
    return torch.cat([geo,roi,f[:,26:],wrist,delta],1)
class Contact(nn.Module):
    def __init__(self,dim):
        super().__init__()
        assert dim==2726
        self.register_buffer('mu',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.geometry=nn.Sequential(nn.Linear(43,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.sight=nn.Sequential(nn.Conv2d(4,12,3,padding=1,stride=2),nn.GroupNorm(3,12),nn.SiLU(),
             nn.Conv2d(12,20,3,padding=1,stride=2),nn.GroupNorm(4,20),nn.SiLU(),nn.Flatten(),
             nn.Linear(480,48),nn.LayerNorm(48),nn.SiLU())
        self.semantic=nn.Sequential(nn.Dropout(.22),nn.Linear(1147,48),nn.LayerNorm(48),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(136,80),nn.SiLU(),nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))
        self.aux=nn.Linear(96,2)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
    def moments(self,x):
        with torch.no_grad():
            self.mu.copy_(x.mean(0));self.scale.copy_((x.var(0)+.00001).sqrt())
    def forward(self,x):
        a=3*torch.tanh((x-self.mu)/(3*self.scale))
        q=self.geometry(a[:,:43])
        glimpse=self.sight(a[:,43:1579].reshape(-1,4,16,24))
        vis=torch.cat([glimpse,self.semantic(a[:,1579:])],1)
        return self.mix(torch.cat([q,vis],1)).squeeze(1),self.aux(vis)
    def step(self,x,f):return self.forward(vector(x,f))[0]
def load_contact(path):
    c=load(path)
    assert c['parent']==sha(A23)
    m=Contact(c['dim'])
    m.load_state_dict(c['params'],strict=True)
    return m.cuda().eval().requires_grad_(False)
