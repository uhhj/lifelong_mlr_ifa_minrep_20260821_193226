"""Release intent and learned disengagement motion on the frozen MLR+IFA representation."""
import torch
from torch import nn
from torch.nn import functional as F
# No timers, deployment range comparisons, sample-count locks, or commands in this module.
class Adapter(nn.Module):
    def __init__(self,mode,center,scale):
        super().__init__()
        self.register_buffer('center',center.float())
        self.register_buffer('scale',scale.float())
        self.mode=mode
        self.intent=nn.Sequential(nn.Linear(12+(0,12,24)[mode],48),nn.SiLU(),nn.Dropout(.10),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
        self.scene=nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,12),nn.Tanh())
        self.semantic=nn.Sequential(nn.Linear(36,20),nn.SiLU(),nn.Linear(20,12),nn.Tanh())
        self.exit=nn.Sequential(nn.Linear(22+(0,12,24)[mode],48),nn.SiLU(),nn.Dropout(.08),nn.Linear(48,40),nn.SiLU(),nn.Linear(40,7))
    def forward(self,x,progress,origin):
        # First 23 values are geometry (XYZ, four translation differences, eight apertures).
        xyz=x[:,:3]
        d=x[:,3:15].view(-1,4,3)
        motion=d[:,:,1]
        w=x[:,15:23]
        grip=w[:,7]
        runs=torch.stack([(progress-115.)/35.,(xyz[:,1]-95.)/35.,motion[:,0]/15.,motion[:,1]/10.,
                motion[:,2]/6.,motion[:,3]/4.,(motion[:,0]-motion[:,1]*2.)/9.,
                (grip-12.)/6.,(w[:,0]-grip)/9.,(w[:,5]-grip)/5.,
                (xyz[:,0]-210.)/32.,(xyz[:,2]-18.)/22.],1)
        release=torch.cat([(w-18.)/13.,(grip-origin)[:,None]/14.,(grip-w[:,0])[:,None]/18.,
                            d.flatten(1)/10.],1)
        if self.mode>0:
            norm=(x[:,23:]-self.center)/self.scale
            top=self.scene(norm[:,:72])
            emb=self.semantic(norm[:,72:])
            vis=top if self.mode==1 else torch.cat([top,emb],1)
            runs=torch.cat([runs,vis],1)
            release=torch.cat([release,vis],1)
        return torch.cat([self.intent(runs),self.exit(release)],1)
