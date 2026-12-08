"""Train50 I1 ODE. CLI: run subset output station first_log second_log stage."""
from pathlib import Path
import sys,os,json,hashlib,math,time,copy
import numpy as np
import torch
def boot(run,subset):
    sys.path[:0]=[str(run/'code'),str(subset)]
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    import train as T,use50,model,eef4geo as G
    globals().update(T=T,S=use50,M=model,G=G)
def read(path):return json.loads(path.read_bytes())
def say(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
def sha(p):return T.file_hash(p)
def dig(a):return hashlib.sha256(a.tobytes()).hexdigest()
def plan(run,subset,out,station,files):
    return dict(dataset=sha(subset/'selection.json'),subset_hashes=sha(subset/'hashes.json'),
        original={n:sha(run/'code'/n) for n in ('train.py','model.py','train_graph_resume.py','evaluate.py','evaluate_v3.py','train_v3.py')},
        implementation={n:sha(out/'code'/n) for n in ('eef4train.py','eef4geo.py')},
        camera=sha(station/'wrist_camera.json'),archives=[sha(p) for p in files],
        groups=dict(A='absolute joint; feedback',B='absolute joint; train only: 30% whole normalized state dropout; otherwise iid 1 degree Gaussian on six joints clipped at 3 degrees',
          C='local relative EEF; feedback',D='local relative EEF; no numeric feedback and no previous action on either head'),
        common=dict(epochs=50,batch=32,micro=8,updates=16050,seed=42,history=8,horizon=8,ema=.995,lr=1e-4,warmup=500,
            train_windows=8458,start_windows=41,mid_chains=7299,chain='same windows, no cross-block recursion',mask='v3',grip='continuous masked; evaluate at 50 mm',
            schedule_epochs=100,loss='normalized MSE arm + masked SmoothL1 gripper; no change in arm vs grip loss coefficients',
            action='A/B expert prior, original ordinary perturbation and contraction. C/D fixed zero ODE start, xyz mm in current tool axes plus SO3 log radians relative to feedback at observation. No numerical anchor perturbation for relative heads.',
            selection='minimize per-episode median approach_mm, then endpoint_mm, rotation_deg, epoch among epochs 5:5:50. Lock all four before held-out test. Compare final epoch separately.'),
        imagenet=sha(Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'))
def ready(ds):
    ordinary=ds.starts['train']
    starts=list(ds.first)
    extra=[i+8*k for i in starts for k in range(ds.length[i])]
    ii=np.unique(np.r_[ordinary,extra]).astype(int)
    return ii
def relative_table(ds):
    ids=ready(ds)
    q=ds.state[ids,:6].astype(float)[:,None,:]
    t=ds.command[ids[:,None]+np.arange(8),:6].astype(float)
    y=G.relative(q,t)
    assert y.shape==t.shape and np.isfinite(y).all()
    sc=np.maximum(np.percentile(abs(y),99,axis=(0,1)),[1.,1.,1.,.01,.01,.01])
    tab=np.full((len(ds.state),8,6),np.nan,dtype=np.float32)
    tab[ids]=y
    return ids,tab,sc,q,t
def meta_for(ds,g,pre):
    meta=copy.deepcopy(ds.metadata)
    if g in 'CD':
        meta['command_scale'][:6]=pre['scale']
        meta['command_center'][:6]=[0.]*6
    return meta
def audit(run,subset,out,station,files):
    from subset50 import verify_source
    source=verify_source(run)
    assert all(sha(subset/k)==v for k,v in read(subset/'hashes.json').items())
    ds=S.load(run,subset)
    assert source==ds.selection['source']
    assert [len(ds.starts[k]) for k in ['train','val','test']]==[8458,1429,1335]
    assert len(ds.first)==41 and len(ds.middle)==7299
    assert sha(subset/'selection.json')=='3a38e5d6dee3fcfbcb3a577cf7042adb02df630065224360e8a9bdd2ded3b370'
    assert len(files)==2 and [p.name[9:15] for p in files]==['134912','135056']
    assert all(sha(subset/(k+'.npy'))==source[k+'.npy'] for k in ['val','test'])
    ids,tab,sc,q,t=relative_table(ds)
    assert len(np.unique(ids))==len(ids)
    check=G.check(q,t)
    frames=np.load(subset/'train_frames.npy',allow_pickle=False)
    assert len(frames)==10330 and np.isin(ids[:,None]+np.arange(8),frames).all()
    old=read(subset/'audit.json'); assert old['holdout_identical']
    rows=[];hist=hashlib.sha256()
    for e in range(1,51):
        h=hashlib.sha256();n=0
        for b,ordn,_ in ds.plans(e,'B'):
            h.update(b.astype('<i8').tobytes());h.update(ordn.tobytes())
            n+=b.size
            assert np.isfinite(tab[b]).all()
        assert n==10243
        rows.append(h.hexdigest())
    p=plan(run,subset,out,station,files)
    pre=dict(protocol=p,at=T.stamp(),source=source,check=check,scale=sc.tolist(),relative_label_sha=dig(tab[ids]),train_label_rows=len(ids),
        splits={k:v['counts'] for k,v in ds.selection['splits'].items()},epoch_rows=rows,verified=True)
    T.json_write(out/'preflight.json',pre)
    say(geometry=check,scale=sc.tolist(),verified=True)
def conditions(m,g,q,prev,noise=None,drop=None):
    if g=='D':
        obs=torch.zeros_like(q)
    else:
        obs=m.state_normalized(q)
        if g=='B' and noise is not None:
            obs=obs.clone()
            obs[:,:6]+=noise/m.state_scale[:6]
            obs=torch.where(drop,0.,obs)
    anchor=torch.zeros_like(q[:,:6]) if g in 'CD' else m.command_normalized(prev)[:,:6]
    return obs,anchor.contiguous()
@torch.inference_mode()
def predict(model,group,images,q,prev):
    dev=model.command_scale.device
    a=torch.as_tensor(np.ascontiguousarray(images),device=dev)
    assert a.ndim==6 and tuple(a.shape[1:4])==(8,2,3)
    state,prior=[torch.as_tensor(np.array(z,copy=True),dtype=torch.float32,device=dev) for z in (q,prev)]
    obs,start=conditions(model,group,state,prior)
    hist=torch.arange(len(a)*8,device=dev).reshape(-1,8)
    with T.precision(dev):
        y=model.denormalize(model(a.flatten(0,1),hist,obs,start)).float().cpu().numpy().astype(float)
    if group in 'CD':xyz,R=G.compose(np.asarray(q,dtype=float)[:,None,:6],y[:,:,:6])
    else:xyz,R=G.fk(y[:,:,:6])
    return xyz,R,y[:,:,6]
def build(ds,g,pre,weights=True):
    torch.manual_seed(T.SEED)
    w=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth' if weights else None
    return M.I1Policy(meta_for(ds,g,pre),weights=w).to(device='cuda',memory_format=torch.channels_last)
def load_ema(ds,g,pre,p):
    ck=torch.load(p,map_location='cpu',weights_only=True)
    assert ck['group']==g and ck['protocol']==pre['protocol']
    m=build(ds,g,pre,False)
    for k in ['state_center','state_scale','command_scale','command_center']:
        assert torch.equal(ck['ema'][k],getattr(m,k).cpu())
    m.load_state_dict(ck['ema'])
    return m.eval()
def transform(m,g,q,prior,future,relative,perturb,noise,drop):
    obs,start=conditions(m,g,q,prior,noise,drop)
    if g in 'AB':start,target=T.normalize_supervision(m,prior,future,perturb)
    else:
        labels=future.clone()
        labels[:,:,:6]=relative
        target=m.command_normalized(labels)
    return obs,start.contiguous(),target
def pass_epoch(m,ema,opt,ds,tab,g,epoch,out,expected,smoke=False):
    dev=torch.device('cuda')
    m.train()
    start_time=time.monotonic()
    sums=torch.zeros(2,device=dev)
    totals=[0,0]
    gen=torch.Generator(device=dev).manual_seed(6000+T.SEED+epoch)
    aug=torch.Generator(device=dev).manual_seed(96000+T.SEED+epoch)
    jitter_rng=np.random.default_rng(3000+T.SEED+epoch)
    sigma=torch.as_tensor(ds.motion_scales(),device=dev)
    h=hashlib.sha256()
    for b,(blocks,ordinary,_) in enumerate(ds.plans(epoch,'B'),1):
        h.update(blocks.astype('<i8').tobytes());h.update(ordinary.tobytes())
        n=blocks.size; valid=int(ds.valid[blocks.reshape(-1,1)+np.arange(8)].sum())
        totals[0]+=n*48;totals[1]+=valid
        jt=T.jitter_parameters(jitter_rng)
        delta=torch.randn((n,6),generator=gen,device=dev)*sigma
        delta*=(torch.rand((n,1),generator=gen,device=dev)<.5)
        delta*=torch.as_tensor(ordinary.reshape(n,1),device=dev)
        noise=torch.randn((n,6),generator=aug,device=dev).clamp(-3,3)*math.radians(1.)
        drop=torch.rand((n,1),generator=aug,device=dev)<.30
        for param in opt.param_groups:param['lr']=T.lr_at((epoch-1)*321+b-1,321)
        opt.zero_grad(set_to_none=True)
        raw=[]
        for k,ids in enumerate(blocks):
            rgb,rev,q,prior,future,mask=ds.pack(ids,dev)
            ix=slice(8*k,8*k+len(ids))
            rel=torch.as_tensor(tab[ids],device=dev)
            obs,anchor,target=transform(m,g,q,prior,future,rel,delta[ix],noise[ix],drop[ix])
            if smoke:
                assert torch.isfinite(target).all()
                assert np.array_equal(mask.cpu().numpy(),ds.valid[ids[:,None]+np.arange(8)])
                if g in 'CD':
                    assert torch.count_nonzero(anchor)==0
                    torch.testing.assert_close(m.denormalize(target)[:,:,:6],rel,atol=1e-5,rtol=1e-5)
                if g=='D':assert torch.count_nonzero(obs)==0
                if g=='B':assert torch.count_nonzero(obs[drop[ix].flatten()])==0
                if k==0:
                    assert torch.equal(prior[:2],q[:2])
                    for j in (0,1):assert np.array_equal(rgb[rev[j,:7]].cpu().numpy(),ds.extra[ds.first[ids[j]]])
            with T.precision(dev):pred=m(rgb,rev,obs,anchor,jt)
            if smoke:raw.append(pred.detach().cpu())
            arm,jaw=T.loss_sums(pred,target,mask)
            (arm/(n*48)+jaw/max(1,valid)).backward()
            sums+=torch.stack([arm.detach(),jaw.detach()])
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if smoke:
            grads=[float(next(x.parameters()).grad.norm()) for x in m.encoders]
            assert min(grads)>0 and float(norm)>0 and torch.isfinite(torch.cat(raw)).all()
            assert m.gripper[-1].weight.grad.norm()>0 and m.field.output.weight.grad.norm()>0
        opt.step();T.ema_step(ema,m)
        if smoke:
            return torch.cat(raw),dict(grad=float(norm),vision=grads,n=n,valid=valid,rows=h.hexdigest(),dropped=int(drop.sum()) if g=='B' else 0,
                 losses=(sums.cpu().numpy()/np.array(totals)).tolist())
        if b in (1,10,40,80,120,160,200,240,280,320):
            T.json_write(out/'status.json',dict(stage='training',at=T.stamp(),group=g,epoch=epoch,batch=b,steps=(epoch-1)*321+b,
                seconds=time.monotonic()-start_time,losses=(sums.cpu().numpy()/np.array(totals)).tolist()))
    assert b==321 and h.hexdigest()==expected and totals[0]==10243*48
    return dict(epoch=epoch,steps=epoch*321,seconds=time.monotonic()-start_time,losses=(sums.cpu().numpy()/np.array(totals)).tolist(),rows=h.hexdigest())
def fit(ds,g,out,pre,smoke=False):
    ids,tab,sc,_,_=relative_table(ds)
    assert dig(tab[ids])==pre['relative_label_sha'] and np.allclose(sc,pre['scale'])
    dev=torch.device('cuda')
    def fresh():
        m=build(ds,g,pre)
        return m,copy.deepcopy(m).eval().requires_grad_(False),T.make_optimizer(m,dev)
    m,ema,opt=fresh()
    if smoke:
        # Check information flow on real histories. Decoding to world coordinates happens later.
        with torch.no_grad():
            rgb,rev,q,prior,_,_=ds.pack(ds.starts['train'][:8],dev)
            alt=q+.12;alt[:,6]+=15.
            def probe(f,p):
                obs,start=conditions(m,g,f,p)
                with T.precision(dev):return m(rgb,rev,obs,start).float()
            base=probe(q,prior)
            dp=float((base-probe(q,prior+.2)).abs().max())
            dq=float((base-probe(alt,prior)).abs().max())
            if g in 'CD':assert dp==0
            else:assert dp>0
            if g=='D':assert dq==0
            else:assert dq>0
        trace,stats=pass_epoch(m,ema,opt,ds,tab,g,1,out,None,True)
        if g=='B':assert 0<stats['dropped']<32
        stats.update(feedback_max_change=dq,previous_max_change=dp)
        del opt,ema,m
        m,ema,opt=fresh()
        epoch=0
    else:
        out.mkdir(exist_ok=True)
        epoch=0;history=[]
        if (out/'latest.pt').exists():
            last=torch.load(out/'latest.pt',weights_only=True,map_location='cpu')
            assert last['protocol']==pre['protocol'] and last['group']==g
            m.load_state_dict(last['model']);ema.load_state_dict(last['ema']);opt.load_state_dict(last['optim'])
            history=last['history'];epoch=last['epoch']
            assert epoch==len(history)
            del last
    import train_graph_resume as graph
    graph.install(T)(m,ds,ds.starts['train'][:8],dev)
    if smoke:
        out.mkdir(exist_ok=True)
        check,gr=pass_epoch(m,ema,opt,ds,tab,g,1,out,None,True)
        torch.testing.assert_close(trace,check,rtol=2e-4,atol=2e-5)
        assert gr['rows']==stats['rows']
        stats.update(graph_max_diff=float((trace-check).abs().max()),gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
        ck=out/('smoke_'+g+'.pt')
        T.checkpoint_write(ck,dict(ema=ema.state_dict(),group=g,protocol=pre['protocol']))
        restored=load_ema(ds,g,pre,ck)
        assert all(torch.equal(t,restored.state_dict()[n]) for n,t in ema.state_dict().items())
        import eef4eval
        val=eef4eval.evaluate(restored,g,ROOT,STATION,'val')
        stats['smoke_val_mm']=val['summary']['approach_mm']
        assert math.isfinite(stats['smoke_val_mm'])
        T.json_write(out/(g+'.json'),stats)
        say(group=g,smoke=stats)
        return
    for e in range(epoch+1,51):
        rec=pass_epoch(m,ema,opt,ds,tab,g,e,out,pre['epoch_rows'][e-1])
        history.append(rec)
        ck=dict(ema=ema.state_dict(),epoch=e,group=g,protocol=pre['protocol'])
        if e%5==0:T.checkpoint_write(out/f'ema_{e:03}.pt',ck)
        T.checkpoint_write(out/'latest.pt',dict(**ck,model=m.state_dict(),optim=opt.state_dict(),history=history))
        T.json_write(out/'history.json',history)
        note=dict(stage='epoch_complete',at=T.stamp(),group=g,**rec)
        T.json_write(out/'status.json',note);say(**note)
    assert len(history)==50 and history[-1]['steps']==16050
    hashes={p.name:sha(p) for p in sorted(out.glob('ema_*.pt'))}
    assert len(hashes)==10
    T.json_write(out/'status.json',dict(stage='complete',at=T.stamp(),group=g,steps=16050,epoch=50,sha=hashes))

def score(ds,g,out,pre,final):
    import eef4eval
    d=out/g
    status=read(d/'status.json')
    assert status['stage']=='complete'
    def evaluate(e,split):
        ck=d/f'ema_{e:03}.pt'
        assert sha(ck)==status['sha'][ck.name]
        m=load_ema(ds,g,pre,ck)
        ans=eef4eval.evaluate(m,g,ROOT,STATION,split,FILES if split=='test' else None)
        return dict(epoch=e,weight=sha(ck),**ans)
    if not final:
        vals=[evaluate(e,'val') for e in range(5,51,5)]
        key=lambda v:tuple(v['summary'][k] for k in ('approach_mm','endpoint_mm','rotation_deg'))+(v['epoch'],)
        best=min(vals,key=key)
        T.json_write(d/'selection.json',dict(chosen=best['epoch'],weight=best['weight'],candidates=vals))
        say(g=g,chosen=best['epoch'],score=key(best))
    else:
        lock=read(out/'selection_lock.json')
        assert all(sha(out/k/'selection.json')==v for k,v in lock.items()) and len(lock)==4
        winner=read(d/'selection.json')
        res=evaluate(winner['chosen'],'test')
        assert res['weight']==winner['weight']
        last=evaluate(50,'test') if res['epoch']!=50 else res
        T.json_write(d/'acceptance.json',dict(selected=res,epoch50=last))
        say(group=g,accepted=res['epoch'],summary=res['summary'])
if __name__=='__main__':
    sys.modules['eef4train']=sys.modules[__name__]
    ROOT,SUBSET,OUT,STATION,F1,F2=map(Path,sys.argv[1:7])
    FILES=[F1,F2];stage=sys.argv[7]
    boot(ROOT,SUBSET)
    if stage=='audit':audit(ROOT,SUBSET,OUT,STATION,FILES)
    else:
        pre=read(OUT/'preflight.json')
        assert pre['verified'] and pre['protocol']==plan(ROOT,SUBSET,OUT,STATION,FILES)
        ds=S.load(ROOT,SUBSET)
        g=stage[-1];assert g in 'ABCD'
        if stage.startswith('smoke'):fit(ds,g,OUT/'smoke',pre,True)
        elif stage.startswith('train'):
            assert read(OUT/'smoke_pass.json')['protocol']==pre['protocol']
            fit(ds,g,OUT/g,pre)
        elif stage.startswith(('val','test')):score(ds,g,OUT,pre,stage.startswith('test'))
        else:raise ValueError(stage)
