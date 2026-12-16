"""I2-specific post-grasp schedule derived from B3 OBS35 and delay E03."""
import sys,math,time,copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import train5 as tr
from train5 import T,geom,ROOT,read
from score5 import direction
from train_p0 import memory
D=ROOT/'post'
P=ROOT/'JP0'
POST=P/'weights/ema_010.pt'
GROUPS=['CMD','OBS']
SEED=42
EPOCHS=50
STEPS=321
device=torch.device('cuda')
# First pull, then block approach, grasp, carry, release and push.
SHARES=[3,5,3,2,3,3,3,4,3,3]
def model(ds):
    return tr.load_ema(ds,POST,read(P/'preflight.json'))
def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def anchors(ds):
    ids=ds.starts['train'].astype(int)
    marks=[ds.markers[j] for j in ds.owner[ids]]
    assert all(m['split']=='train' for m in marks)
    close=np.array([m['close'] for m in marks])
    post=ids>close
    ok=(ids+8 < np.array([m['stop'] for m in marks]))
    ok &= ~ds.gap[ids[:,None]+np.arange(-7,8)].any(1)
    keep=ok & post
    ids=ids[keep]
    marks=[ds.markers[j] for j in ds.owner[ids]]
    assert all(m['start']<=i-7 and i+8<m['stop'] for m,i in zip(marks,ids))
    assert len(set(ds.owner[ids]))==50
    phases=np.array([0 if i<m['hold'] else 1 if i<m['pull10'] else 2 if i<m['pull50'] else
                     3 if i<m['release']-8 else 4 if i<m['release']+8 else 5 if i<m['second'][0]-8 else 6 if i<m['second'][1]+4 else 7 if i<m['second'][4]-8 else 8 if i<m['push'] else 9 for i,m in zip(ids,marks)])
    hist=[]
    for i,m in zip(ids,marks):
        last=[]
        for z in range(i-1,max(m['start']-1,i-49),-1):
            if not ds.valid[z] or ds.gap[z]:break
            last.append(int(ds.jaw[z] in (1,2)))
        hist.append(memory(last[::-1]))
    obs=ds.inputs[ids].copy()
    assert np.all(obs[:,:6]==0)
    obs[:,:4]=np.array(hist)
    anchor=ds.state[ids,None,:6].astype(float)
    cp=ds.command[ids[:,None]+np.arange(8),:6].astype(float)
    fp=ds.state[ids[:,None]+np.arange(1,9),:6].astype(float)
    y=np.array([geom.relative(anchor,cp),geom.relative(anchor,fp)])
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[0],ds.relative[ids],atol=1e-5,rtol=1e-6)
    errors=[]
    for goal,labels in zip([cp,fp],y):
        p,R=geom.compose(anchor,labels)
        x,Q=geom.fk(goal)
        errors.append([float(np.max(np.linalg.norm(x-p,axis=-1))),float(geom.rotation_deg(R,Q).max())])
    assert np.max(errors)<1e-6
    axis,_=direction(ds)
    _,rot=geom.fk(anchor[:,0])
    local=np.array([*axis,0.])@rot
    jaw=ds.jaw[ids[:,None]+np.arange(8)]
    valid=ds.valid[ids[:,None]+np.arange(8)]
    assert np.all((jaw>=0)&(jaw<4))
    info=dict(eligible=len(ids),episodes=len(set(ds.owner[ids])),windows_by_phase=np.bincount(phases).tolist(),
        excluded_tail_or_gap=int((post&~ok).sum()),axis=axis.tolist(),roundtrip_mm_deg=errors,
        windows=array_hash(ids),history=array_hash(obs),jaw=array_hash(jaw),mask=array_hash(valid),
        labels=[array_hash(a.astype(np.float32)) for a in y],valid_steps=int(valid.sum()),
        mean_shift_mm=float(np.linalg.norm(y[0,:,-1,:3]-y[1,:,-1,:3],axis=1).mean()))
    assert min(info['windows_by_phase'])>0
    return ids,phases,obs,y.astype(np.float32),local,jaw,valid,info

def plan(phases):
    rng=np.random.default_rng(SEED)
    pools=[np.flatnonzero(phases==k) for k in range(len(SHARES))]
    rows=np.concatenate([rng.choice(pool,size=(EPOCHS,STEPS,n)) for pool,n in zip(pools,SHARES)],2)
    return rows


@torch.no_grad()
def encode(net,images):
    rgb=torch.as_tensor(np.ascontiguousarray(images),device=device)
    idx=torch.arange(len(images)*8,device=device).reshape(-1,8)
    with T.precision(device):
        return net.encode(rgb.flatten(0,1),idx).detach().float()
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


class Tune(Engine):
    def __init__(self,net,cond,tabs,target,weight):
        super().__init__(net,cond,tabs,'OBS')
        self.net.gripper.eval().requires_grad_(False)
        self.head=self.net.field
        self.ema=copy.deepcopy(self.head).eval().requires_grad_(False)
        self.params=list(self.head.parameters())
        self.grads=[p.grad for p in self.params]
        self.shadow=list(self.ema.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=3e-5,weight_decay=1e-4,fused=True)
        self.target=target
        self.w=weight
        self.linear=torch.arange(1,9,device=device).float()[None,:]/8

    def loss(self):
        ids=self.ids
        x=self.obs[ids]
        m=self.noise[:,0]
        x[:,6]=torch.where(m<.65,(self.noise[:,1]-self.net.state_center[6])/self.net.state_scale[6],x[:,6])
        # A stalled grasp looks like an earlier approach. During training only,
        # use an older, intact eight-frame window of this same demonstration.
        delayed=(m<.4)&self.w[ids].bool()
        earlier=self.past[ids,(m*16).long().remainder(4)]
        visual=torch.where(delayed,earlier,ids)
        pred=self.net.integrate(x.new_zeros((len(ids),6)),x,self.cond[visual]).float()
        scale=self.net.command_scale[:6]
        axis=self.axis[ids].float()
        actual=self.rel[ids]
        error=(pred*scale-actual)
        axial=(error[:,:,:3]*axis[:,None,:]).sum(-1)
        transverse=error[:,:,:3]-axial[...,None]*axis[:,None,:]
        emphasis=self.w[ids]
        projected=(pred[:,:,:3]*scale[:3]*axis[:,None,:]).sum(-1)
        augmented=self.target[ids]
        goal=torch.where(delayed[:,None],augmented,(actual[:,:,:3]*axis[:,None,:]).sum(-1))
        # Penalize transverse drift on the shifted views while preserving clean measurements.
        transverse=transverse+delayed[:,None,None]*.75*(actual[:,:,:3]-
            (actual[:,:,:3]*axis[:,None,:]).sum(-1,keepdim=True)*axis[:,None,:])
        directional=F.smooth_l1_loss(projected/10.,goal/10.,reduction='none')
        arm=((transverse/15.).square().mean((1,2))+(error[:,:,3:]/scale[3:]).square().mean((1,2)))
        smooth=((error[:,1:,:3]-error[:,:-1,:3])/10.).square().mean()
        loss=torch.stack([(arm*(1+emphasis*1.4)).mean(),
              (directional.mean(1)*(1+emphasis*2)).mean(),
              (F.relu(goal[:,-1]-projected[:,-1]).div(9.).square()*emphasis*(.35+delayed*2.)).mean(),.18*smooth])
        return loss,pred.detach(),projected.detach()

