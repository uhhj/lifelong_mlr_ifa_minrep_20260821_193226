"""J-P0. Train from the same initialization and plans as the original J run."""
import os, sys, json, hashlib, time, fcntl
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import train5 as tr
from train5 import T, geom, read, OLD, ROOT
from score5 import direction

D = Path(__file__).resolve().parent
REF = ROOT / 'variants/J'
MEM = (1,8,24,48)
DEVICE = torch.device('cuda')
def protocol(ds):
    orig=tr.protocol(ds)
    assert orig == read(REF/'preflight.json')['protocol']
    return dict(**orig,p0=dict(name='J-P0',code=T.file_hash(Path(__file__)),
        initial='same seed and ResNet as J, no continuation',
        prior_close_occupancy=list(MEM), prior_mask_rate=.08, prior_scale=2.,
        input='four fractions of prior closed intentions, two zeros, J normalized current opening',
        width_shift='per sample p=0.50 add U(8,17) mm to current width only, cap at 70',
        cross_chunk='extra binary CE on valid starts within an ongoing grip, pull start emphasis; consistency only if labels match',
        arm='normalized supervised MSE x2 from hold up to pull50 and x3 before pull10, plus local-axis progress loss on moving labels',
        selection='val 8, all 8 block offsets; min risk then approach, endpoint, epoch',
        risk='4*early rate +2*close miss +2*release miss +2*reopen rate +3*(1-pair hit) +2*(1-init hit) + approach_mm/15 + endpoint_mm/30',
        paired='adjacent complete 8-step blocks, all 16 close/hold and both d8 >5 mm; also report d1 and lateral displacement',
        field='locked validation pick and epoch35 vs original J35, never used in selection'))
def memory(history):
    x=np.asarray(history,np.float32)
    return np.array([2.*x[-w:].sum()/w for w in MEM],np.float32)

def prepare(ds):
    n=len(ds.state)
    closed=np.isin(ds.jaw,[1,2])
    x=np.zeros((n,4),np.float32)
    phase=np.zeros(n,np.int64)
    edge=np.zeros(n,np.float32)
    for j,m in enumerate(ds.markers):
        if m['split']!='train':continue
        past=[]
        for i in range(m['start'],m['stop']):
            if i==m['start'] or ds.gap[i-1] or not ds.valid[i-1]:past=[]
            x[i]=memory(past)
            if past and ds.valid[i] and past[-1] and closed[i]:edge[i]=1
            past.append(int(closed[i]))
        phase[m['hold']:m['pull10']]=2
        phase[m['pull10']:m['pull50']]=1
    ids=np.array(sorted(list(ds.starts['train'])+list(ds.first)))
    assert np.isfinite(ds.inputs[ids]).all() and not np.any(ds.inputs[ids,:6])
    obs=ds.inputs.copy()
    obs[ids,:4]=x[ids]
    it=ids[:,None]+np.arange(8)
    y=ds.jaw[it]
    ok=ds.valid[it]
    axis,_=direction(ds)
    _,rot=geom.fk(ds.state[ids,:6].astype(float))
    local=np.zeros((n,3),np.float32)
    local[ids]=np.array([*axis,0.]) @ rot
    expected=np.sum(ds.relative[ids,:,:3]*local[ids,None],axis=2)
    active=(phase[ids]>0) & (expected[:,-1]>5) & ok.all(1) & np.isin(y,[1,2]).all(1)
    # Check every prior feature against a separately indexed, strictly past slice.
    for i in ids:
        start=ds.markers[ds.owner[i]]['start']
        for k,w in enumerate(MEM):
            valid=0
            for t in range(i-1,max(start-1,i-w-1),-1):
                if ds.gap[t] or not ds.valid[t]:break
                valid+=int(closed[t])
            assert abs(obs[i,k]-2*valid/w)<1e-6
    assert (x[list(ds.first)]==0).all()
    # Flat weights used only at admissible training anchors.
    progress=np.zeros(n,np.float32)
    progress[ids]=active
    info=dict(axis=axis.tolist(),windows=len(ids),history_checked=len(ids)*len(MEM),
              continuation=int(edge[ids].sum()),hold_to_pull10=int((phase[ids]==2).sum()),
              pull10_to_pull50=int((phase[ids]==1).sum()),moving=int(active.sum()),
              initiation_moving=int((active &(phase[ids]==2)).sum()),mask=int(ok.sum()),
              hash=hashlib.sha256(obs[ids].astype('<f4').tobytes()).hexdigest())
    return obs,local,phase.astype(np.float32),progress,edge,info

def losses(arm,jaw,scale,rel,y,ok,phase,axis,progress,edge,weight,den):
    # weight masks graph padding. Only original labels contribute.
    lab=rel/scale
    base=(arm-lab).square().mean((1,2))
    out=(arm[:,:,:3]*scale[:3]*axis[:,None]).sum(-1)
    expert=(rel[:,:,:3]*axis[:,None]).sum(-1)
    # Increase importance of true outward endpoints without prescribing motion in other phases.
    short=F.relu(torch.minimum(expert[:,-1],expert.new_full((),15.))-out[:,-1])
    ahead=F.smooth_l1_loss(out[:,-1]/15.,expert[:,-1]/15.,reduction='none')+.5*(short/15.).square()
    arm_loss=(base*(1+phase)*weight).sum()/den[0]
    pull_loss=(ahead*progress*weight).sum()/den[0]
    ce=F.cross_entropy(jaw.flatten(0,1),y.flatten(),reduction='none').reshape(-1,8)
    is_closed=(y==1)|(y==2)
    logodds=torch.logsumexp(jaw[:,:,1:3],-1)-torch.logaddexp(jaw[:,:,0],jaw[:,:,3])
    binary=F.binary_cross_entropy_with_logits(logodds,is_closed.float(),reduction='none')
    prob=logodds.sigmoid()
    same=ok[:,1:]*ok[:,:-1]*(is_closed[:,1:]==is_closed[:,:-1])
    consistency=((prob[:,1:]-prob[:,:-1]).square()*same).sum(1)
    cls=((ce+.3*binary)*ok*weight[:,None]).sum()/den[1]
    # Reopening during an expert grip costs extra only on a valid closed-to-closed boundary.
    boundary=((.65*edge*binary[:,0]+.25*consistency/7)*weight).sum()/den[0]
    return torch.stack([arm_loss,.38*pull_loss,cls,boundary])

class Engine:
    """Capture fixed-shape forward and backward; keep optimizer steps outside the graph."""
    def __init__(self,ds,model,prepared):
        self.ds,self.model=ds,model
        obs,axis,phase,progress,edge,self.info=prepared
        self.tables=[torch.as_tensor(a,device=DEVICE) for a in
            [obs,axis,phase,progress,edge,ds.relative.copy(),ds.jaw,ds.valid.astype(np.float32)]]
        n=len(ds.images)
        self.frames=torch.zeros((n+len(ds.extra)*7,2,3,144,192),device=DEVICE,dtype=torch.uint8)
        # Populate training images only, including the valid startup prefixes.
        for j,m in enumerate(ds.markers):
            if m['split']!='train':continue
            a,b=m['start'],m['stop']
            self.frames[a:b].copy_(torch.from_numpy(ds.images[a:b].copy()))
            if a in ds.first:self.frames[n+7*j:n+7*j+7].copy_(torch.from_numpy(ds.extra[j].copy()))
        self.history=np.arange(n)[:,None]+np.arange(-7,1)
        for i,j in ds.first.items():self.history[i,:7]=n+7*j+np.arange(7)
        self.buf=torch.empty(8+64+64+8+8+8+8+2,dtype=torch.float32,device=DEVICE)
        self.graphs={}
        self.jy=torch.arange(144,device=DEVICE)
        self.jx=torch.arange(192,device=DEVICE)
        self.off=torch.arange(8,device=DEVICE)
        for t in self.model.parameters():t.grad=torch.zeros_like(t)
        self.grads=[p.grad for p in model.parameters()]

    def load(self,ids,jit,rng,n,valid):
        hist=self.history[ids]
        unique,rev=np.unique(hist,return_inverse=True)
        count=len(ids)
        b=np.zeros(len(self.buf),np.float32)
        b[:8]=ids[0];b[:count]=ids
        b[8:8+len(unique)]=unique
        b[72:72+count*8]=rev.flatten()
        b[136:136+count]=1.
        b[144:152]=np.array(jit).reshape(-1)
        b[152:160]=(rng.random(8)>=.08)
        b[160:168]=rng.uniform(8,17,8)*(rng.random(8)<.5)
        b[168:]=n, max(valid,1)
        self.buf.copy_(torch.from_numpy(b),non_blocking=True)
        return next(k for k in (36,50,64) if k>=len(unique))

    def unpack(self,k):
        b=self.buf
        ids=b[:8].long()
        rgb=self.frames.index_select(0,b[8:8+k].long())
        rev=b[72:136].long().view(8,8)
        jit=b[144:152].view(2,4)
        obs,axis,phase,progress,edge,rel,y,ok=self.tables
        x=obs.index_select(0,ids)
        x[:,:4]*=b[152:160,None]
        ceiling=(70-self.model.state_center[6])/self.model.state_scale[6]
        x[:,6]=torch.minimum(x[:,6]+b[160:168]/self.model.state_scale[6],ceiling)
        future=ids[:,None]+self.off
        return (rgb,rev,jit,x,rel[ids],y[future],ok[future],phase[ids],axis[ids],
                progress[ids],edge[ids],b[136:144],b[168:])

    def core(self,k,reference=None):
        model=self.model
        rgb,rev,jit,x,rel,y,ok,phase,axis,progress,edge,weight,den=self.unpack(k)
        start=torch.zeros((8,6),device=DEVICE)
        with T.precision(DEVICE):
            if reference is not None:
                arm,logits=model(rgb,rev,x,start,reference)
            else:
                # Original per-view translation and gain, with the crop indices on device.
                streams=[]
                for v,encoder in enumerate(model.encoders):
                    im=rgb[:,v].to(dtype=torch.float32,memory_format=torch.channels_last)/255.
                    y0,x0=jit[v,0].long(),jit[v,1].long()
                    im=F.pad(im,(4,4,4,4),mode='replicate').permute(0,2,3,1)
                    im=im[:,self.jy[:,None]+4+y0,self.jx[None]+4+x0,:].permute(0,3,1,2)
                    im=(im*jit[v,2]+jit[v,3]).clamp_(0,1)
                    im=((im-model.rgb_center)/model.rgb_scale).contiguous(memory_format=torch.channels_last)
                    streams.append(encoder(im)[rev].flatten(1))
                cond=model.condition(torch.cat(streams,dim=-1))
                arm=model.integrate(start,x,cond)
                logits=model.gripper(torch.cat((cond,x),-1)).float().view(8,8,4)
        loss=losses(arm.float(),logits,model.command_scale[:6],rel,y,ok,phase,axis,progress,edge,weight,den)
        loss.sum().backward()
        return loss.detach(), torch.cat((arm.float(),logits),dim=-1).detach()

    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for k in [36,50,64]:
                for _ in range(2):
                    torch._foreach_zero_(self.grads)
                    self.core(k)
                torch._foreach_zero_(self.grads)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    result=self.core(k)
                self.graphs[k]=g,result
            torch._foreach_zero_(self.grads)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
    def step(self,k):
        graph,result=self.graphs[k]
        graph.replay()
        return result

def smoke(ds,engine,model,ema,opt,pre):
    folder=D/'smoke'
    folder.mkdir(exist_ok=True)
    probes=ds.starts['train'][:8]
    rng=np.random.default_rng(3201)
    jit=T.jitter_parameters(rng)
    assert engine.load(probes,jit,rng,8,64)==36
    engine.capture()
    blocks=next(ds.plans(1,"B"))[0]
    valid=int(ds.valid[blocks.reshape(-1,1)+np.arange(8)].sum())
    traces=[]
    records=[]
    for test in (True,False):
        torch._foreach_zero_(engine.grads)
        rng=np.random.default_rng(392)
        trace=[]
        acc=torch.zeros(4,device=DEVICE)
        for ids in blocks:
            k=engine.load(ids,jit,rng,32,valid)
            if test:
                rgb,rev,_,obs,rel,y,ok,*_=engine.unpack(k)
                real,idx,*_=ds.pack(ids,DEVICE)
                assert torch.equal(rgb[rev],real[idx])
                np.testing.assert_array_equal(ok.cpu().numpy(),ds.valid[ids[:,None]+np.arange(8)])
                np.testing.assert_array_equal(y.cpu().numpy(),ds.jaw[ids[:,None]+np.arange(8)])
                assert torch.isfinite(obs).all() and torch.isfinite(rel).all()
                val,output=engine.core(k,reference=jit)
            else:val,output=engine.step(k)
            trace.append(output.clone())
            acc+=val
        traces.append(torch.cat(trace))
        records.append((acc.cpu().numpy().tolist(),torch.cat([g.detach().flatten()[:128] for g in engine.grads]).clone()))
    torch.testing.assert_close(*traces,atol=2e-5,rtol=2e-4)
    torch.testing.assert_close(records[0][1],records[1][1],atol=1e-5,rtol=1e-3)
    assert all(t.grad is grad for t,grad in zip(model.parameters(),engine.grads))
    assert all(next(v.parameters()).grad.norm()>0 for v in model.encoders)
    assert model.gripper[-1].weight.grad.norm()>0 and model.field.output.weight.grad.norm()>0
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    T.ema_step(ema,model)
    torch._foreach_zero_(engine.grads)
    # Do not allow the three-sample final batch to contribute five padded targets.
    tail=ds.starts['train'][-3:]
    k=engine.load(tail,jit,rng,3,int(ds.valid[tail[:,None]+np.arange(8)].sum()))
    assert engine.unpack(k)[-2].sum()==3
    loss,_=engine.step(k)
    assert torch.isfinite(loss).all()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    ck=folder/'ema.pt'
    T.checkpoint_write(ck,dict(ema=ema.state_dict(),epoch=0,steps=0,group='J',protocol=pre['protocol']))
    loaded=tr.load_ema(ds,ck,pre)
    assert all(torch.equal(w,loaded.state_dict()[n]) for n,w in ema.state_dict().items())
    import score5
    ix=ds.starts['val'][:8]
    rgb=ds.images[ix[:,None]+np.arange(-7,1)]
    xyz,rot,cls=score5.predict(loaded,rgb,ds.state[ix],ds.inputs[ix])
    assert xyz.shape==(8,8,3) and cls.shape==(8,8)
    rec=dict(batch=32,valid=valid,tail=3,validation=8,passed=True,graph_diff=float((traces[0]-traces[1]).abs().max()),
       grad_diff=float((records[0][1]-records[1][1]).abs().max()),grad=float(norm),loss=records[1][0],
       ema_reload=True,peak_gpu_mib=round(torch.cuda.max_memory_allocated()/2**20,1),at=T.stamp(),
       code=T.file_hash(Path(__file__)),check=T.file_hash(D/'preflight.json'))
    T.json_write(folder/'pass.json',rec)
    print(json.dumps(rec),flush=True)

def train(ds,engine,model,ema,opt,pre):
    dest=D/'weights'
    dest.mkdir(exist_ok=True)
    rec=read(D/'smoke/pass.json')
    assert rec['passed'] and rec['check']==T.file_hash(D/'preflight.json')
    last=dest/'latest.pt'
    hist=[]
    if last.is_file():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        assert ck['protocol']==pre['protocol'] and ck['steps']==321*ck['epoch']==321*len(ck['history'])
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optim'])
        hist=ck['history']
        del ck
    probe=ds.starts['train'][:8]
    engine.load(probe,T.jitter_parameters(np.random.default_rng(0)),np.random.default_rng(1),8,64)
    engine.capture()
    for epoch in range(len(hist)+1,51):
        jitter=np.random.default_rng(3000+T.SEED+epoch)
        rng=np.random.default_rng(20000+T.SEED+epoch)
        sums=torch.zeros(4,device=DEVICE)
        finger=hashlib.sha256()
        started=time.monotonic()
        for b,(blocks,ordinary,_) in enumerate(ds.plans(epoch,'B'),1):
            finger.update(blocks.astype('<i8').tobytes())
            finger.update(ordinary.tobytes())
            n=blocks.size
            valid=int(ds.valid[blocks.reshape(-1,1)+np.arange(8)].sum())
            jt=T.jitter_parameters(jitter)
            steps=(epoch-1)*321+b
            for param in opt.param_groups:param['lr']=T.lr_at(steps-1,321)
            torch._foreach_zero_(engine.grads)
            for ids in blocks:
                k=engine.load(ids,jt,rng,n,valid)
                loss,_=engine.step(k)
                sums+=loss
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            T.ema_step(ema,model)
            if b in (1,10,40,80,120,160,200,240,280,320):
                status=dict(stage='training',epoch=epoch,batch=b,steps=steps,losses=(sums/b).tolist(),seconds=time.monotonic()-started,at=T.stamp())
                T.json_write(dest/'status.json',status)
        counts=np.sum(ds.batch_counts,axis=0).tolist()
        assert b==321 and dict(rows=finger.hexdigest(),count=counts)==pre['epoch_plan'][epoch-1]
        assert ds.sampled_episodes.sum()==10243
        assert all(p.grad is g for p,g in zip(model.parameters(),engine.grads))
        assert all(int(s['step'])==steps for s in opt.state.values())
        item=dict(epoch=epoch,steps=steps,rows=finger.hexdigest(),batch_counts=counts,
                  phase_counts=ds.phase_counts.tolist(),episode_counts=ds.sampled_episodes.tolist(),
                  losses=(sums/b).tolist(),seconds=time.monotonic()-started,at=T.stamp())
        hist.append(item)
        ck=dict(ema=ema.state_dict(),epoch=epoch,steps=steps,group='J',protocol=pre['protocol'])
        if epoch%5==0:
            T.checkpoint_write(dest/f'ema_{epoch:03d}.pt',ck)
        T.checkpoint_write(last,dict(**ck,model=model.state_dict(),optim=opt.state_dict(),history=hist))
        T.json_write(dest/'history.json',hist)
        T.json_write(dest/'status.json',dict(stage='epoch_complete',**item))
        print(json.dumps({k:item[k] for k in ('at','epoch','steps','seconds','losses')}),flush=True)
    assert len(hist)==50 and hist[-1]['steps']==16050
    hashes={p.name:T.file_hash(p) for p in sorted(dest.glob('ema_*.pt'))}
    assert len(hashes)==10
    T.json_write(dest/'status.json',dict(stage='complete',at=T.stamp(),steps=16050,epoch=50,sha=hashes))

def main(action):
    trc=read(D/'precheck.json')
    assert trc['preflight_matches'] and trc['fingerprint']==T.file_hash(D/'indices/preflight.json')
    pre=read(D/'indices/preflight.json')
    ds=tr.Dataset('J')
    pre['protocol']=protocol(ds)
    parts=prepare(ds)
    pre['p0_stats']=parts[-1]
    if action=='smoke':
        assert not (D/'weights').exists()
        T.json_write(D/'preflight.json',pre)
    else:assert read(D/'preflight.json')==pre and action=='train'
    model,ema,opt=tr.fresh(ds)
    model.train()
    engine=Engine(ds,model,parts)
    print(json.dumps(parts[-1]),flush=True)
    (smoke if action=='smoke' else train)(ds,engine,model,ema,opt,pre)
if __name__=='__main__':
    with (D/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])
