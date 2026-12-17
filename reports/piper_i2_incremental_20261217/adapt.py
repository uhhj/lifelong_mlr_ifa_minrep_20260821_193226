"""PiPER incremental stage 1. Preserve the E10 front end, adapt only GPT and GMM."""
from pool import *
from repo_parts import OfficialGPT2Decoder,GMMHead,make_linear_schedule_with_warmup
import copy

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        p=CFG['policy']
        self.temporal_transformer=OfficialGPT2Decoder(512,6,8,p['transformer_dropout'],max_position_embeddings=32,train=True)
        self.policy_head=GMMHead(512,7,num_modes=p['num_gmm_modes'],min_std=1e-4)
        assert sha(ROOT/'ep009.pt')==PARENT
        checkpoint=torch.load(ROOT/'ep009.pt',weights_only=True,map_location='cpu',mmap=True)
        params={k:v for k,v in checkpoint['params'].items()if k.startswith(('temporal_transformer.','policy_head.'))}
        self.load_state_dict(params,strict=True)
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not self.training):
            z=self.temporal_transformer(x.flatten(1,2))[:,-4].float()
        return z,self.policy_head.forward_fn(z)

def nll(pred,y,mask):
    mu,sd,logits=pred
    v=-.5*((y[:,None,:]-mu)/sd).square()-sd.log()-.5*math.log(2*math.pi)
    joint=v[:,:,:6].sum(-1)+torch.where(mask[:,None],v[:,:,6],0.)
    return -torch.logsumexp(F.log_softmax(logits,dim=1)+joint,dim=1)

def angle(z,x,ids,peers):
    # Same angle hinge as runbook_core, with a static mask for CUDA graphs.
    if not peers:return z.sum()*0.
    keep=(ids==3).float()
    norm=lambda a:a/(a.norm(p=2,dim=-1,keepdim=True)+1.e-8)
    theta=lambda a:torch.acos((norm(z)*norm(a)).sum(-1).clamp(-1+1.e-6,1-1.e-6))
    pos=theta(x[:,0,0])
    return torch.stack([(torch.relu(pos-theta(neg)+.7*phi)*keep).sum()/keep.sum().clamp_min(1.)
                        for neg,phi in peers]).mean()

def data(sp,ids=None):
    features=[];rows=[];y=[];valid=[];labels=[];width=[]
    for k,name in enumerate(TASK_NAMES):
        if ids is not None and name not in ids:continue
        raw=cached(k,sp)
        ix=torch.tensor(ids[name]) if ids else torch.arange(len(raw['index']))
        rows.append(raw['index'][ix]+sum(map(len,features)))
        features.append(raw['feature'])
        y.append(raw['actions'][ix])
        valid.append(raw['mask'][ix])
        labels.append(torch.full((len(ix),),k))
        w,q,_,_=load_data(k,sp)
        width.append(torch.tensor(q[w[ix.numpy(),-1],6]))
    return tuple(torch.cat(v).cuda()for v in [features,rows,y,valid,labels,width])

def batch(d,ix):
    x,w,y,m,k,_=d
    return x[w[ix]],y[ix],m[ix],k[ix]

@torch.no_grad()
def report(net,d):
    net.eval()
    losses=[];out=[]
    for ix in torch.arange(len(d[1]),device='cuda').split(128):
        x,y,m,k=batch(d,ix)
        _,pred=net(x)
        mu,sd,logits=pred
        losses.append(nll(pred,y,m))
        out.append(mu[torch.arange(len(ix),device='cuda'),logits.argmax(1)])
    loss=torch.cat(losses)
    assert torch.isfinite(loss).all()
    pred=torch.cat(out)
    _,_,y,valid,k,g=d
    u=torch.tensor(CFG['input']['action_units'],device='cuda')
    err=(pred-y)*u
    stats={}
    for i,name in enumerate(TASK_NAMES):
        t=k==i
        good=t&valid
        a=err[t,:6].rad2deg()
        close=g[good]+y[good,6]*u[6]<50.
        est=g[good]+pred[good,6]*u[6]<50.
        stats[name]=dict(n=int(t.sum()),nll=loss[t].mean().item(),mae=a.abs().mean().item(),
            rmse=a.square().mean().sqrt().item(),jaw_n=int(good.sum()),jaw_mae_mm=err[good,6].abs().mean().item(),
            jaw_agree=(close==est).float().mean().item(),closed_matches=int((close&est).sum()),true_closed=int(close.sum()))
    return stats

def setup():
    seed(42)
    torch.cuda.set_per_process_memory_fraction(.78)
    sig=read(OUT/'encoder.json')
    assert sig['parent']==PARENT and sig['export']==sha(OUT/'export.json')
    info,ids=bank()
    tr=data('train',ids)
    va=data('val')
    neg={};peers=[]
    net=Decoder().cuda()
    assert len(tr[1])==len(ids['I2']) and bool((tr[4]==3).all()) and len(va[1])==7800
    return net,tr,va,info,neg,peers

def objective(net,d,ix,peers):
    x,y,m,k=batch(d,ix)
    z,p=net(x)
    bc=nll(p,y,m).mean()
    aux=angle(z,x,k,peers)
    return bc,aux,bc+.1*aux

def optimizer(net,n):
    opt=torch.optim.AdamW(net.parameters(),**CFG['train']['optimizer']['kwargs'],fused=True)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,make_linear_schedule_with_warmup(500,n))
    return opt,schedule

def smoke():
    net,tr,va,info,neg,peers=setup()
    initial=report(net,va)
    print('baseline',initial,flush=True)
    save('base.json',initial)
    net.train()
    opt,lr=optimizer(net,math.ceil(len(tr[1])/10)*100)
    checks=[]
    for ix in [torch.arange(10,device='cuda'),torch.where(~tr[3])[0][:10],torch.arange(len(tr[1])-10,len(tr[1]),device='cuda')]:
        assert len(ix)>0
        x,y,m,k=batch(tr,ix)
        z,p=net(x)
        aux=angle(z,x,k,peers)
        ref=ifa_loss(z,x,k,3,info,neg,.7)
        torch.testing.assert_close(aux,ref,atol=1e-6,rtol=1e-5)
        bc=nll(p,y,m)
        dist=net.policy_head(z)
        expected=Policy.nll(None,dist,y,m)
        torch.testing.assert_close(bc,expected,atol=.00015,rtol=1e-5)
        loss=bc.mean()+.1*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn=nn.utils.clip_grad_norm_(net.parameters(),100.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        checks.append([loss.item(),aux.item(),gn.item()])
    assert all(torch.isfinite(v).all()for v in net.parameters())
    save('smoke.json',dict(batches=checks,weight=.1,gamma=.7,peers=len(peers),
          peak_mib=torch.cuda.max_memory_reserved()/2**20,updated=sum(p.numel() for p in net.parameters())))
    print('smoke',checks,flush=True)
if __name__=='__main__':smoke()
