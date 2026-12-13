"""Fit two independent post-grasp ODE heads. Frozen trunk features never leave RAM."""
from stages_lab import *
from torch.nn import functional as F
import copy, math
torch.set_num_threads(2)
device=torch.device('cuda')

@torch.no_grad()
def encode(net,images):
    rgb=torch.as_tensor(np.ascontiguousarray(images),device=device)
    idx=torch.arange(len(images)*8,device=device).reshape(-1,8)
    with T.precision(device):
        return net.encode(rgb.flatten(0,1),idx).detach().float()

def setup(ds):
    check=read(D/'index.json')
    assert T.file_hash(D/'stages_lab.py')==check['code']
    assert T.file_hash(POST)==HASH_P and T.file_hash(FRONT)==HASH_J
    assert check['profile']==protocol()
    ids,phase,obs,rel,axis,jaw,valid,info=anchors(ds)
    assert check['data']==info
    grid=plan(phase)
    assert array_hash(grid)==check['planned']
    # Same per-window perturbations and sample order for both branches.
    rng=np.random.default_rng(20261213)
    aug=np.zeros((*grid.shape,2),np.float32)
    aug[...,0]=rng.random(grid.shape)>=.08
    aug[...,1]=(rng.random(grid.shape)<.5)*rng.uniform(8,17,grid.shape)
    post=model(ds)
    cond=torch.cat([encode(post,ds.images[ix[:,None]+np.arange(-7,1)]) for ix in np.array_split(ids,math.ceil(len(ids)/28))])
    assert torch.isfinite(cond).all()
    train=[torch.as_tensor(z,device=device) for z in
        [obs.astype(np.float32),axis.astype(np.float32),jaw,valid.astype(np.float32),phase,grid,aug,rel]]
    return post,cond,train

def forward(net,cond,obs):
    start=obs.new_zeros((len(obs),6))
    with T.precision(device):
        pred=net.integrate(start,obs,cond)
        logits=net.gripper(torch.cat([cond,obs],-1)).float().reshape(-1,8,4)
    return pred.float(),logits

class Engine:
    def __init__(self,net,cond,tabs,g):
        self.net=net
        self.cond=cond
        self.obs,self.axis,self.jaw,self.valid,self.phase,self.grid,self.aug,rel=tabs
        self.rel=rel[GROUPS.index(g)]
        self.ids=self.grid[0,0].clone()
        self.noise=self.aug[0,0].clone()
        net.requires_grad_(False)
        self.head=torch.nn.ModuleDict({'field':net.field,'gripper':net.gripper})
        self.head.train().requires_grad_(True)
        self.ema=copy.deepcopy(self.head).eval().requires_grad_(False)
        self.params=list(self.head.parameters())
        for param in self.params:
            param.grad=torch.zeros_like(param)
        self.grads=[p.grad for p in self.params]
        self.shadow=list(self.ema.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=3e-5,weight_decay=1e-4,fused=True)

    def loss(self):
        ids,noise=self.ids,self.noise
        obs=self.obs[ids]
        obs[:,:4]*=noise[:,0:1]
        scale=self.net.state_scale[6]
        obs[:,6]=torch.minimum(obs[:,6]+noise[:,1]/scale,(70-self.net.state_center[6])/scale)
        pred,logits=forward(self.net,self.cond[ids],obs)
        y=self.jaw[ids]
        valid=self.valid[ids]
        phase=self.phase[ids]
        lab=self.rel[ids]
        s=self.net.command_scale[:6]
        local=self.axis[ids]
        delta=pred-lab/s
        # Target direction and minimizing the full trajectory discrepancy; no fixed action bias.
        a=phase==0
        b=phase==1
        c=phase==2
        arm=(delta.square().mean((1,2))*(1+.5*a+1.5*b+.75*c)).mean()
        end=((pred[:,-1,:3]*s[:3])*local).sum(-1)
        truth=(lab[:,-1,:3]*local).sum(-1)
        keep=((y==1)|(y==2))
        moving=(b|c)&(truth>5)&keep.all(1)&valid.bool().all(1)
        proj=(F.smooth_l1_loss(end/15.,truth/15.,reduction='none')+
              .5*(F.relu(truth.clamp(max=15.)-end)/15.).square())
        pull=(proj*moving).sum()/moving.sum().clamp(min=1)
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape(-1,8)
        odds=torch.logsumexp(logits[:,:,1:3],-1)-torch.logaddexp(logits[:,:,0],logits[:,:,3])
        binary=F.binary_cross_entropy_with_logits(odds,keep.float(),reduction='none')
        weights=valid*(1+.35*(phase[:,None]==4))
        jaw=((ce+.3*binary)*weights).sum()/weights.sum().clamp(min=1)
        same=(keep[:,1:]==keep[:,:-1])*valid[:,1:]*valid[:,:-1]
        consecutive=(odds.sigmoid()[:,1:]-odds.sigmoid()[:,:-1]).square()
        boundary=(binary[:,0]*keep[:,0]*valid[:,0]).mean()+.3*(consecutive*same).mean()
        return torch.stack([arm,.32*pull,jaw,.55*boundary]),pred.detach(),logits.detach()

    def backward(self):
        torch._foreach_zero_(self.grads)
        loss,pred,jaw=self.loss()
        loss.sum().backward()
        return loss.detach(),pred,jaw

    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.backward()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.saved=self.backward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    def step(self,epoch,batch):
        self.ids.copy_(self.grid[epoch-1,batch])
        self.noise.copy_(self.aug[epoch-1,batch])
        n=(epoch-1)*STEPS+batch+1
        lr=3e-5*min(1.,n/500)*(.5+.5*math.cos(math.pi*max(n-500,0)/(STEPS*EPOCHS-500)))
        self.opt.param_groups[0]['lr']=lr
        self.graph.replay()
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,foreach=True)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.shadow,[p.detach() for p in self.params],.005)
        return self.saved[0],norm

def smoke(engine,ds,g):
    engine.ids.copy_(engine.grid[0,2])
    engine.noise.copy_(engine.aug[0,2])
    eager=[v.clone() for v in engine.backward()]
    original=torch.cat([q.flatten()[:96] for q in engine.grads]).clone()
    engine.graph.replay()
    errors=[float((a-b).abs().max()) for a,b in zip(eager,engine.saved)]
    diff=float((torch.cat([q.flatten()[:96] for q in engine.grads])-original).abs().max())
    assert max(errors)<1e-4 and diff<1e-4
    assert engine.net.field.output.weight.grad.norm()>0 and engine.net.gripper[-1].weight.grad.norm()>0
    initial=engine.net.gripper[-1].weight.detach().clone()
    for k in range(3):
        loss,norm=engine.step(1,k)
        assert torch.isfinite(norm) and torch.isfinite(loss).all()
    assert not torch.equal(initial,engine.net.gripper[-1].weight)
    assert not any(p.grad is not None for p in engine.net.encoders.parameters())
    path=D/g/'smoke.pt'
    T.checkpoint_write(path,dict(ema=engine.ema.state_dict()))
    r=torch.load(path,map_location='cpu',weights_only=True)
    assert all(torch.equal(v.cpu(),r['ema'][k]) for k,v in engine.ema.state_dict().items())
    clone=model(ds)
    clone.field.load_state_dict(engine.ema.field.state_dict())
    clone.gripper.load_state_dict(engine.ema.gripper.state_dict())
    ix=ds.starts['val'][:8]
    im=ds.images[ix[:,None]+np.arange(-7,1)]
    x=torch.as_tensor(ds.inputs[ix],device=device)
    with torch.no_grad():
        arm,logits=forward(clone,encode(clone,im),x)
        assert arm.shape==(8,8,6) and logits.shape==(8,8,4)
        assert torch.isfinite(arm).all() and torch.isfinite(logits).all()
    return dict(branch=g,passed=True,batch=32,updates=3,validation=len(ix),graph_errors=errors,
                gradient_diff=diff,ema_reload=True,loss=loss.tolist(),grad_norm=float(norm))

def run():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ds=tr.Dataset('J')
    post,cond,tabs=setup(ds)
    source=T.file_hash(Path(__file__))
    smoke_only='--smoke' in sys.argv
    rec=dict(train_code=source,index=T.file_hash(D/'index.json'),augmentation=array_hash(tabs[6].cpu().numpy()),
             condition_hash=array_hash(cond.cpu().numpy()))
    if not smoke_only:
        check=read(D/'smoke.json')
        assert all(check[k]==v for k,v in rec.items()) and all(v['passed'] for v in check['probes'])
    probes=[]
    for g in GROUPS:
        out=D/g
        out.mkdir(exist_ok=True)
        if not smoke_only and (out/'complete.json').exists():
            assert read(out/'complete.json')['train_code']==source
            continue
        engine=Engine(copy.deepcopy(post),cond,tabs,g)
        engine.capture()
        if smoke_only:
            probes.append(smoke(engine,ds,g))
            del engine
            continue
        hist=[]
        path=out/'resume.pt'
        if path.exists():
            last=torch.load(path,map_location='cuda',weights_only=True)
            assert last['config']==rec and last['group']==g
            engine.head.load_state_dict(last['head'])
            engine.ema.load_state_dict(last['ema'])
            engine.opt.load_state_dict(last['opt'])
            hist=last['history']
            del last
        for epoch in range(len(hist)+1,EPOCHS+1):
            at=time.monotonic()
            total=torch.zeros(4,device=device)
            norms=torch.zeros((),device=device)
            for b in range(STEPS):
                loss,norm=engine.step(epoch,b)
                total+=loss
                norms+=norm
                if b in (0,50,150,250):
                    T.json_write(D/'status.json',dict(stage='training',group=g,epoch=epoch,step=(epoch-1)*STEPS+b+1,at=T.stamp()))
            assert torch.isfinite(total).all() and torch.isfinite(norms)
            assert all(p.grad is v for p,v in zip(engine.params,engine.grads))
            assert all(int(v['step'])==epoch*STEPS for v in engine.opt.state.values())
            row=dict(epoch=epoch,updates=epoch*STEPS,group=g,loss=(total/STEPS).tolist(),
                     norm=float(norms/STEPS),seconds=round(time.monotonic()-at,3),at=T.stamp())
            hist.append(row)
            print(json.dumps(row),flush=True)
            if epoch%5==0:
                ck=dict(ema=engine.ema.state_dict(),epoch=epoch,updates=epoch*STEPS,group=g,config=rec)
                T.checkpoint_write(out/f'ema_{epoch:03d}.pt',ck)
                T.checkpoint_write(path,dict(**ck,head=engine.head.state_dict(),opt=engine.opt.state_dict(),history=hist))
                T.json_write(out/'history.json',hist)
        hashes={p.name:T.file_hash(p) for p in out.glob('ema_*.pt')}
        assert len(hashes)==10 and len(hist)==50
        T.json_write(out/'complete.json',dict(**rec,at=T.stamp(),updates=hist[-1]['updates'],hashes=hashes,
                     history_hash=T.file_hash(out/'history.json')))
        del engine
    if smoke_only:
        result=dict(**rec,at=T.stamp(),probes=probes,peak_mb=torch.cuda.max_memory_allocated()/2**20)
        T.json_write(D/'smoke.json',result)
        print(json.dumps(result))
    else:
        T.json_write(D/'status.json',dict(stage='trained',at=T.stamp(),groups=GROUPS,updates=2*EPOCHS*STEPS))

if __name__=='__main__':run()
