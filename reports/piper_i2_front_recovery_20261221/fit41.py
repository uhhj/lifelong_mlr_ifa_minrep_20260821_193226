"""Train corrections to a frozen MLR+IFA policy on CPU using the original 50 demonstrations."""
from front41 import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
class Delta(nn.Module):
    def __init__(self,n,width):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(n,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.choice=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,2))
        self.local=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,36),nn.Tanh(),nn.Linear(36,6))
    def forward(self,x):
        z=self.stem(x)
        return torch.cat([self.choice(z),self.local(z)],1)
def arrays(sp):
    a=data('front_'+sp)
    return [torch.from_numpy(a[k])for k in ('inputs','labels','acts','wt')]
def train(name,seed,cost,steps=1800):
    torch.manual_seed(seed);np.random.seed(seed)
    x,y,u,wt=arrays('train');vx,vy,vu,_=arrays('val')
    model=Delta(x.shape[1],64)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    record=[]
    weights=torch.tensor([1.,cost]);dirs=torch.tensor([1.1,1.,1.65,.48,.6,.5])
    def loss(ids):
        inp=x[ids]
        pred=model(inp+.035*torch.randn_like(inp))
        labels=y[ids]
        ce=F.cross_entropy(pred[:,:2],labels,weight=weights,reduction='none')
        arm=(F.smooth_l1_loss(pred[:,2:],u[ids],reduction='none',beta=.45)*dirs).sum(1)
        return ((ce+arm*(labels.float()+.005)*.65)*wt[ids]).mean()
    p=loss(torch.arange(256)[::4]);p.backward()
    assert torch.isfinite(p).item()and all(torch.isfinite(k.grad).all()for k in model.parameters())
    emit('smoke',name,float(p.detach()))
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        ids=torch.randint(len(y),(384,))
        val=loss(ids)
        val.backward()
        opt.step();sch.step()
        if step in (50,300,600,900,1200,1500,steps):
            with torch.inference_mode():
                t=model(vx)
                prob=t[:,:2].softmax(1)[:,1];err=(t[:,2:]-vu).abs()
                m=vy==1;recall=(prob[m]>.5).float().mean()
                false=(prob[~m]>.5).float().mean()
                down=m&(vu[:,2]>1.)
                d=(t[down,4]<0).float().mean()
                l=err[m].mean()
                info=dict(key=name+'_'+str(step),step=step,loss=float(val.detach()),recall=float(recall),false=float(false),
                  down=float(d),arm_mae=float(l),score=float(2.5*(1.-recall)+4.*false+l*.40+2*d))
                record.append(info)
                emit(name,step,round(info['score'],4),round(float(recall),3),round(float(false),4))
                torch.jit.trace(model.eval(),vx[:2]).save(str(D/(info['key']+'.pt')))
    return record
if __name__=='__main__':
    results=[]
    for i,(seed,cost) in enumerate([(41601,1.),(41602,2.),(41603,3.8)]):
        results.extend(train('align'+str(i),seed,cost))
    order=sorted(results,key=lambda q:q['score'])
    save('front_select',dict(best=order[0],order=order))
    emit('COMPLETE',order[0])
