from context41 import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
def dataset(sp):
    a=data('ctx_'+sp)
    return [torch.from_numpy(a[k])for k in ('x','y','wt')]
def learn(seed,weight,key):
    x,y,w=dataset('train');xx,yy,ww=dataset('val')
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1800,eta_min=.0001)
    loss_weight=torch.tensor([weight,1.])
    rec=[]
    for k in range(1,1801):
        i=torch.randint(len(y),(512,))
        z=net(x[i]+torch.randn_like(x[i])*.045)
        loss=(F.cross_entropy(z,y[i],weight=loss_weight,reduction='none')*w[i]).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        opt.step();sch.step()
        if k==1:assert torch.isfinite(loss);emit('smoke',key,float(loss.detach()))
        if k%300==0:
            with torch.no_grad():
                t=net(xx).softmax(-1)[:,1]
                pred=t>.5
                recalls=pred[yy==1].float().mean();false=pred[yy==0].float().mean()
                real=data('demo_val')
                a,_,org=first('val')
                s=shift(org[a['j0']],data('origin')['beta'])[a['e']]
                rr=net(torch.from_numpy(available(org,s))).softmax(-1)[:,1].numpy()
                off=int(((rr>.5)&(a['r']<4)&(a['c']>=-50)&a['mask']).sum())
                bad=int(((rr>.5)&(a['r']<4)&(a['c']>=0)&a['mask']).sum())
                info=dict(key=key+'_'+str(k),step=k,false=float(false),recall=float(recalls),disturbed=off,after=bad,
                   score=float(1.-recalls+false*3+.00055*off+.002*bad))
                rec.append(info)
                emit(info['key'],round(info['score'],4),off,bad)
                torch.jit.trace(net.eval(),xx[:4]).save(str(D/(info['key']+'.pt')))
    return rec
if __name__=='__main__':
    order=[]
    for i,w in enumerate([1.,2.,3.5]):order.extend(learn(4110+i,w,'ctx'+str(i)))
    rank=sorted(order,key=lambda c:c['score'])
    save('context_select',dict(best=rank[0],order=rank))
    emit('COMPLETE',rank[0])
