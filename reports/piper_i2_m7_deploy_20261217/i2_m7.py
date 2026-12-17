"""I2 M7 arm tail. M6 owns all upstream predictions and jaw intents."""
from time import monotonic_ns
import numpy as np
import torch
from torch import nn
from catalog import WORK
from i1_eef_ik import fk,solve
from i2_m6 import M6Predictor,repair
from i2_m6_motion import split_goal

class Policy(nn.Module):
    def __init__(self,center,scale):
        super().__init__()
        self.register_buffer('center',center)
        self.register_buffer('scale',scale)
        layers=[]
        n=18
        for nc in [32,48,80,128]:
            layers.extend([nn.Conv2d(n,nc,3,2,1,bias=False),nn.BatchNorm2d(nc),nn.SiLU(),
                           nn.Conv2d(nc,nc,3,1,1,bias=False),nn.BatchNorm2d(nc),nn.SiLU()])
            n=nc
        self.vision=nn.Sequential(*layers,nn.AvgPool2d(2),nn.Flatten(),nn.Linear(128*2*3,192),nn.LayerNorm(192),nn.SiLU())
        self.state=nn.Sequential(nn.Linear(len(center),128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.trunk=nn.Sequential(nn.Linear(320,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.12),nn.Linear(256,192),nn.SiLU())
        self.visual=nn.Linear(192,5)
        self.aux=nn.Linear(192,8)
        self.action=nn.Linear(192,4*48)
    def forward(self,im,features):
        n=len(im)
        z=im.reshape(n,18,72,96).float()/127.5-1
        f=(features-self.center)/self.scale
        if self.training:
            z=z*(1+.08*torch.randn(n,1,1,1,device=z.device))+.065*torch.randn(n,1,1,1,device=z.device)
            f=f+.04*torch.randn_like(f)
        v=self.vision(z.contiguous(memory_format=torch.channels_last))
        h=self.trunk(torch.cat([v,self.state(f)],1))
        info=self.aux(h).float()
        soft=info[:,:4].softmax(1)
        expert=self.action(h).float().view(n,4,8,6)
        return (soft[:,:,None,None]*expert).sum(1),info,self.visual(v).float(),expert

def rgbview(v):
    # T x 2 x 3 x H x W. Keep the external drawer at its native resolution.
    top=v[:,0,:,4:84,40:136]
    wrist=v[:,1,:,0:144,0:192].reshape(len(v),3,72,2,96,2).mean((3,5),dtype=np.float32)
    return np.concatenate([top[:,:,:72],wrist.astype('uint8')],axis=1)
def memory(x):
    low=np.minimum.accumulate(x[:,1])
    high=np.maximum.accumulate(x[:,2])
    rise=np.maximum.accumulate(x[:,1]-low)
    return np.c_[low,high,rise]
def obs(q,x,h):
    # q and x are aligned [batch,8,*]. h holds running extrema from the open edge only.
    v=x[:,-1]
    return np.c_[q[:,-1,:6],v,h,(x[:,[0,3,5]]-v[:,None]).reshape(len(q),-1),
                 (q[:,[0,4],:6]-q[:,-1:,:6]).reshape(len(q),-1),q[:,[0,4,7],6]]

def flow(chunk,q,t,ratio,rate,ref):
    x=fk(q[None])[0][0]
    idx=np.arange(len(ref))
    xyz=fk(ref)[0]
    dist=((xyz-x)**2).sum(1)/(19**2)+((idx-t)/22)**2
    prob=np.exp(-.5*(dist-dist.min()))
    phase=idx@prob/prob.sum()
    # Follow local displacement with a soft pull to the demonstrations.
    # Alignment is based on current state and elapsed time; no future frames.
    query=phase+np.r_[0,np.arange(1,9)+1.5]
    path=np.stack([np.interp(query,idx,j)for j in ref.T],1)
    return (1-ratio)*chunk+ratio*(q+(path[1:]-path[0])+rate*(path[0]-q))

class M7Predictor(M6Predictor):
    def __init__(self,profile,*,device='cuda'):
        super().__init__(profile,device=device)
        cfg=profile['field_m7']
        z=torch.load(WORK/cfg['network'],map_location=device,weights_only=True)
        self.m7_net=Policy(z['center'],z['scale']).to(device,memory_format=torch.channels_last)
        self.m7_net.load_state_dict(z)
        self.m7_net.eval()
        self.accelerator=device
        self.m7_reference=np.load(WORK/cfg['reference'],allow_pickle=False)['ref']
        self.m7_ratio=cfg['ratio']
        self.m7_rate=cfg['rate']
        self.m7_cube_mm=profile['field_m6']['cube_mm']
        self.reset_history()

    def reset_history(self):
        super().reset_history()
        self._clear_tail(None)

    def _clear_tail(self,execution):
        self.tail_session=execution
        self.m7_widths=[]
        self.tail_positions=[]
        self.weight7=0.
        self.clock7=0.
        self.prev_tick=None
        self.prev_goal=None
        self.tail_chunk=None
        self.m7_blend=0.

    @torch.inference_mode()
    def _arm(self,pixels,q):
        im=rgbview(pixels[[-8,-4,-1]].transpose(0,1,4,2,3))[None]
        history=repair(self.rows)[None].astype(float)
        m=memory(np.array(self.tail_positions))[-1:]
        z=obs(history,fk(history[:,:,:6])[0],m)
        out,aux,_,_=self.m7_net(torch.from_numpy(im).to(self.accelerator),
            torch.as_tensor(z,dtype=torch.float32,device=self.accelerator))
        raw=out[0].cpu().numpy().astype(float)
        r=fk(q[:6])[1]
        rel=np.concatenate([40*raw[:,:3]@r,.18*raw[:,3:]],axis=1)
        self.trace['m7_phase']=int(aux[0,:4].argmax().item())
        return solve(q[:6],rel)

    def predict_window(self,pixels,query,stamps,sequences):
        result=super().predict_window(pixels,query,stamps,sequences)
        if not self.trace['ready']:return result
        session=query['execution']
        if self.tail_session!=session:self._clear_tail(session)
        q=np.asarray(query['q'],dtype=float)
        self.m7_widths.append(q[6])
        self.m7_widths=self.m7_widths[-3:]
        # Use the confirmed last dispatch during execution and simulated
        # jaw decisions in preview. The first dispatch has no predecessor.
        previous=self.prev_goal
        if session and previous is not None:previous=query['previous_sent'][6]
        goal=split_goal(result[6],previous,self.trace['m6_stage'],self.m7_cube_mm)
        if not self.tail_positions and previous==self.m7_cube_mm and goal==55:
            self.origin=float(np.median(self.m7_widths))
            self.tail_positions.append(fk(q[:6])[0])
        elif self.tail_positions:
            self.tail_positions.append(fk(q[:6])[0])
        if self.tail_positions:
            self.weight7=max(self.weight7,float(np.clip((q[6]-self.origin)/max(1.e-6,55.-self.origin),0.,1.)))
            if self.trace['recomputed']:
                candidate=self._arm(pixels,q)
            # Measure progress at inference completion. There is no access to
            # a future send time, and this computation introduces no wait.
            tick=monotonic_ns()
            self.clock7+=self.weight7*(tick-self.prev_tick)*30.e-9
            if self.trace['recomputed']:
                self.tail_chunk=flow(candidate,q[:6],self.clock7,self.m7_ratio,self.m7_rate,self.m7_reference)
                self.m7_blend=self.weight7
            if self.tail_chunk is not None:
                base=np.asarray(result[:6],dtype=float)
                result[:6]=(base+self.m7_blend*(self.tail_chunk[self.trace['offset']]-base)).tolist()
        self.trace.update(policy_stage='M7',m7_progress=self.clock7,m7_blend=self.m7_blend,
                          m7_post=bool(self.tail_positions),m7_goal_mm=goal)
        self.prev_tick=tick if self.tail_positions else monotonic_ns()
        self.prev_goal=goal
        return result
