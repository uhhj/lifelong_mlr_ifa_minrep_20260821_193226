"""M7 post-release specialist. Frozen M6 is upstream, no change to jaw intents."""
from features import *
import torch,torch.nn as nn,torch.nn.functional as fn
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.55)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
device='cuda'
epochs=60
batch=128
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
def pack(split):
    a=dict(np.load(D/(split+'.npz')))
    return {k:torch.as_tensor(v,device=device,dtype=torch.uint8 if k=='im' else torch.long if k in ('phase','rank','ix')else torch.float32) for k,v in a.items()}
def data(z,ix):return {k:v[ix]for k,v in z.items()}
def loss(net,d,mode):
    pred,b,v,experts=net(d['im'],d['obs'])
    target=d[mode];ph=d['phase']
    def err(z):return fn.smooth_l1_loss(z,target,beta=.25)
    spec=experts[torch.arange(len(ph),device=device),ph]
    mover=(ph==2)&(target[:,-1,1]>.05)
    direction=(fn.relu(.6*target[:,-1,1]-pred[:,-1,1])*mover.float()).mean()
    pose=err(pred)+.45*err(spec)+.18*direction
    aux=fn.cross_entropy(b[:,:4],ph)+.5*fn.cross_entropy(v[:,:4],ph)
    progress=fn.mse_loss(b[:,4].sigmoid(),d['progress'])+fn.mse_loss(v[:,4].sigmoid(),d['progress'])
    return pose+.07*aux+.17*progress+.15*fn.smooth_l1_loss(b[:,5:],d['goal'],beta=.3)
def make(z):
    f=z['obs']
    return Policy(f.mean(0),f.std(0).clamp_min(.001)).to(device,memory_format=torch.channels_last)
@torch.inference_mode()
def evaluate(net,z):
    net.eval()
    pred=[];scores=[]
    for i in range(0,len(z['im']),batch):
        d=data(z,slice(i,i+batch))
        a,b,_,_=net(d['im'],d['obs'])
        pred.append(a);scores.append(b)
    out=torch.cat(pred);b=torch.cat(scores)
    return metrics(out,b,z),out,b
def metrics(out,b,z):
    phase=z['phase'];lab=z['meas']
    err=((out[:,:,:3]-lab[:,:,:3])*40).norm(dim=-1)
    deg=((out[:,:,3:]-lab[:,:,3:])*.18).norm(dim=-1)*180/np.pi
    def avg(x):return round(x.float().mean().item(),5)
    hit=(phase==2)&(lab[:,-1,1]>.1)
    ma=[avg(err[phase==j])for j in range(4)]
    pos=avg(out[hit,-1,1]>0)
    rev=avg(out[hit,-1,1]<-.05)
    push=avg(abs(out[hit,-1,1]-lab[hit,-1,1])*40)
    acc=avg(b[:,:4].argmax(1)==phase)
    prog=avg(abs(b[:,4].sigmoid()-z['progress']))
    # Same held-out criterion for both labels. Lower is better.
    score=.25*ma[0]+.25*ma[1]+.35*ma[2]+.15*ma[3]+.25*avg(deg)+.2*push+8*(1-pos)+3*(1-acc)+2*prog
    return dict(score=round(score,5),phase_mm=ma,mm=avg(err),deg=avg(deg),advance_y_mae=push,forward=pos,
                reverse=rev,n_forward=int(hit.sum().item()),phase_acc=acc,progress_mae=prog)
def restored(name):
    z=torch.load(D/(name+'.pt'),weights_only=True,map_location=device)
    net=Policy(z['center'],z['scale']).to(device,memory_format=torch.channels_last)
    net.load_state_dict(z);return net.eval()
def train_one(z,val,mode,smoke):
    torch.manual_seed(1707)
    net=make(z)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    n=len(z['im'])
    steps=(n+batch-1)//batch
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0007,epochs=epochs,steps_per_epoch=steps,pct_start=.1)
    weights=torch.tensor([1.,1.6,1.8,.7],device=device)[z['phase']]
    best=1e9;hist=[]
    for ep in range(1,(1 if smoke else epochs)+1):
        net.train()
        order=torch.multinomial(weights,steps*batch,replacement=True)
        means=[]
        for ix in order.view(steps,batch)[:2 if smoke else steps]:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                cost=loss(net,data(z,ix),mode)
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();scheduler.step()
            means.append(cost.detach())
        stats=evaluate(net,val)[0]
        row=dict(epoch=ep,train=round(torch.stack(means).mean().item(),6),**stats)
        assert np.isfinite(row['train']+row['score'])
        hist.append(row)
        if smoke:
            print('smoke',mode,row['train'],flush=True)
            continue
        if row['score']<best:
            torch.save(net.state_dict(),D/(mode+'.pt'))
            best=row['score']
        put(mode+'.json',hist)
        if ep==1 or ep%5==0:
            print(time.strftime('%T'),mode,ep,row['train'],stats['score'],best,flush=True)
    return min(hist,key=lambda r:r['score'])
if __name__=='__main__':
    z=pack('train');val=pack('val')
    for name in ['cmd','meas']:train_one(z,val,name,True)
    put('smoke.json',dict(batches=2,batch=batch,ok=True))
    summary={k:train_one(z,val,k,False) for k in ('cmd','meas')}
    summary['selected']=min(summary,key=lambda k:summary[k]['score'])
    summary['peak_MiB']=int(torch.cuda.max_memory_allocated()/1048576)
    summary['updates']=epochs*((len(z['im'])+batch-1)//batch)
    put('selection.json',summary)
    print('selected',summary['selected'],flush=True)
