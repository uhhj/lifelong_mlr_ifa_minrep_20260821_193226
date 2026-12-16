"""Train the I2 OBS35 branch and the E03 delayed-view pull specialist."""
from post_core import *
def train(stage):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    D.mkdir(exist_ok=True)
    ds=tr.Dataset('J')
    ids,phase,obs,rel,axes,jaw,valid,info=anchors(ds)
    grid=plan(phase)
    assert grid.shape==(50,321,32)
    assert len(info['windows_by_phase'])==10
    print(info,flush=True)
    if stage=='check':
        T.json_write(D/'index.json',dict(data=info,planned=array_hash(grid),slots=SHARES))
        return
    assert read(D/'index.json')==dict(data=info,planned=array_hash(grid),slots=SHARES)
    net=model(ds)
    cond=torch.cat([encode(net,ds.images[ix[:,None]+np.arange(-7,1)]) for ix in np.array_split(ids,math.ceil(len(ids)/28))])
    assert torch.isfinite(cond).all()
    rng=np.random.default_rng(20261213)
    aug=np.zeros((*grid.shape,2),np.float32)
    aug[...,0]=rng.random(grid.shape)>=.08
    aug[...,1]=(rng.random(grid.shape)<.5)*rng.uniform(8,17,grid.shape)
    tabs=[torch.as_tensor(z,device=device) for z in
        [obs.astype(np.float32),axes.astype(np.float32),jaw,valid.astype(np.float32),phase,grid,aug,rel]]
    source=dict(trunk=T.file_hash(POST),features=array_hash(cond.cpu().numpy()),plan=array_hash(grid),slots=SHARES)
    if stage=='OBS':
        out=D/'OBS'
        out.mkdir(exist_ok=True)
        probe=Engine(copy.deepcopy(net),cond,tabs,'OBS')
        probe.capture()
        test=smoke(probe,ds,'OBS')
        T.json_write(out/'smoke.json',test)
        del probe
        engine=Engine(copy.deepcopy(net),cond,tabs,'OBS')
        engine.capture()
        hist=[]
        for e in range(1,36):
            total=torch.zeros(4,device=device)
            for b in range(STEPS):
                loss,norm=engine.step(e,b)
                total+=loss
            assert torch.isfinite(total).all() and torch.isfinite(norm)
            assert all(int(s['step'])==e*STEPS for s in engine.opt.state.values())
            hist.append(dict(epoch=e,updates=e*STEPS,loss=(total/STEPS).tolist(),at=T.stamp()))
            if e%5==0:
                T.checkpoint_write(out/f'ema_{e:03d}.pt',dict(epoch=e,ema=engine.ema.state_dict(),source=source))
            T.json_write(out/'history.json',hist)
            print(hist[-1],flush=True)
        return
    assert stage=='E03'
    ck=torch.load(D/'OBS/ema_035.pt',weights_only=True,map_location='cpu')
    assert ck['source']==source and ck['epoch']==35
    torch.nn.ModuleDict(dict(field=net.field,gripper=net.gripper)).load_state_dict(ck['ema'])
    O=D/'delay'
    O.mkdir(exist_ok=True)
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
    for e in range(1,4):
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
    T.json_write(O/'fitted.json',dict(**rec,updates=STEPS*3,history=T.file_hash(O/'history.json')))

if __name__=='__main__':train(sys.argv[1])
