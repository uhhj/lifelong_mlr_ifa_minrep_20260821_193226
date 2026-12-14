"""Fit the six-axis field only. Frozen J35, frozen OBS35 jaw and frozen image encoders."""
from train_staged import *
from eval_staged import load_branch
from pathlib import Path
O=Path(__file__).resolve().parent/'delay'
O.mkdir(exist_ok=True)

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

def main():
    torch.manual_seed(SEED);np.random.seed(SEED)
    ds=tr.Dataset('J')
    net,cond,tabs=setup(ds)
    load_branch(net,'OBS',35)
    ids,phase,obs,rel,axes,jaw,valid,info=anchors(ds)
    assert info==read(D/'index.json')['data']
    # Learn from the early pulling speed of each demonstration, excluding gaps.
    # Only offline labels change. No direction or state trigger is added at inference.
    axial=(rel[1,:,:,:3]*axes[:,None]).sum(-1)
    usable=valid.all(1)&np.isin(jaw,[1,2]).all(1)
    init=((phase==1)|(phase==2))&usable
    correction=np.zeros(len(ids))
    speeds=[]
    for j in np.unique(ds.owner[ids]):
        episode=ds.owner[ids]==j
        speed=axial[episode&usable&(phase==2),-1]
        if len(speed)==0:speed=axial[episode&usable&(phase==3),-1]
        if len(speed)==0:continue
        reference=max(0.,float(np.quantile(speed,.25)))
        speeds.append(reference)
        choose=episode&init
        # Smooth transition from settling to the demonstrated pull; no change to release labels.
        correction[choose]=np.maximum(0.,min(16.,.65*reference)-axial[choose,-1])
    goal=axial+correction[:,None]*np.linspace(1/8,1,8)
    # Older images only, never crossing a gap or episode boundary.
    weight=init.astype(np.float32)
    past=np.repeat(np.arange(len(ids))[:,None],4,axis=1)
    for k in np.flatnonzero(init):
        pos=ids[k]
        for j,offset in enumerate([3,7,12,18]):
            prev=np.searchsorted(ids,pos-offset)
            if prev<k and ds.owner[ids[prev]]==ds.owner[pos] and not ds.gap[ids[prev]:pos].any():
                past[k,j]=prev
    assert (ids[past]<=ids[:,None]).all() and (ds.owner[ids[past]]==ds.owner[ids][:,None]).all()
    assert not correction[~init].any() and np.isfinite(goal).all()
    # Vary the perceived held width across the two demonstrated and deployed regimes.
    rng=np.random.default_rng(20261214)
    aug=tabs[6]
    aug[...,0]=torch.as_tensor(rng.random(aug.shape[:-1]),device=device)
    deploy=np.where(phase==0, np.clip(ds.state[ids,6]+4.,30.,55.),np.where(phase<=3,30.,ds.state[ids,6]))
    aug[...,1]=torch.as_tensor(deploy[tabs[5].cpu().numpy()]+rng.normal(0,1.3,aug.shape[:-1]),device=device)
    rec=dict(seed=SEED,episodes=info['episodes'],anchors=len(ids),train_only=all(ds.markers[j]['split']=='train' for j in ds.owner[ids]),
             past=array_hash(past),changed=int((correction>0).sum()),held=int(init.sum()),windows=info['windows'],goal=array_hash(goal),
             speeds=np.round(np.percentile(speeds,[10,50,90]),2).tolist(),label_source=T.file_hash(D/'OBS/ema_035.pt'),
             code=T.file_hash(Path(__file__)),grid=array_hash(tabs[5].cpu().numpy()))
    assert rec['train_only'] and rec['grid']==read(D/'index.json')['planned']
    def create():
        engine=Tune(copy.deepcopy(net),cond,tabs,torch.as_tensor(goal,device=device,dtype=torch.float32),
                    torch.as_tensor(weight,device=device))
        engine.past=torch.as_tensor(past,device=device)
        engine.capture()
        return engine
    engine=create()
    engine.ids.copy_(engine.grid[0,0]);engine.noise.copy_(engine.aug[0,0])
    a=engine.backward()[0].clone()
    engine.graph.replay()
    assert torch.isfinite(a).all() and torch.allclose(a,engine.saved[0],atol=.0002)
    for b in range(3):
        loss,norm=engine.step(1,b)
        assert torch.isfinite(loss).all() and torch.isfinite(norm)
    assert any(not torch.equal(u,v) for u,v in zip(net.field.parameters(),engine.params))
    assert all(torch.equal(u,v) for u,v in zip(net.gripper.parameters(),engine.net.gripper.parameters()))
    del engine
    T.json_write(O/'smoke.json',dict(**rec,batch=32,smoke_updates=3))
    print('smoke ok',rec,flush=True)
    engine=create()
    history=[]
    for e in range(1,21):
        start=time.monotonic()
        total=torch.zeros(4,device=device)
        for b in range(STEPS):
            loss,norm=engine.step(e,b)
            total+=loss
        assert torch.isfinite(total).all() and torch.isfinite(norm)
        history.append(dict(epoch=e,loss=(total/STEPS).tolist(),seconds=round(time.monotonic()-start,2)))
        print(history[-1],flush=True)
        if e in (1,2,3,4,6,8,12) or e%5==0:
            h=torch.nn.ModuleDict(dict(field=engine.ema,gripper=net.gripper))
            checkpoint=O/f'ema_{e:03d}.pt'
            T.checkpoint_write(checkpoint,dict(epoch=e,updates=STEPS*e,ema=h.state_dict(),config=rec))
            history[-1]['sha']=T.file_hash(checkpoint)
        T.json_write(O/'history.json',history)
    T.json_write(O/'fitted.json',dict(**rec,updates=STEPS*20,history=T.file_hash(O/'history.json')))
if __name__=='__main__':main()
