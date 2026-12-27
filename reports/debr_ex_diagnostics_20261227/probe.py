"""Read-only, exploratory diagnostics. Run from the parent of experiment roots with CPU-only torch.
Print scalar summaries, never save models, samples or gradient tensors. No optimizer, rollout or policy updates.
"""
from pathlib import Path
import json, sys, os, hashlib, contextlib, io, gc, math, time
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(1)
base=Path('debr_align_1224')
paths={'Random':Path('debr_random_align_exec_1226'),'RA':Path('debr_ra_align_exec_1226'),'KCenter':Path('debr_kcenter_align_exec_1227')}
sys.path.insert(0,str((base/'refs/GOAL_41/src').resolve()))
with contextlib.redirect_stdout(io.StringIO()):
    from libero.lifelong.models.modules.transformer_modules import OfficialGPT2Decoder
    from libero.lifelong.models.policy_head import GMMHead
def js(p):
    return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def load(p, h):
    assert sha(p)==h, p.name
    return torch.load(p,map_location='cpu')
def emit(**x):
    print(json.dumps(x,allow_nan=False),flush=True)
def mean(t):
    return float(t.double().mean())
def free():
    amt=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    assert amt>2600000,'Insufficient free CPU memory'
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_transformer=OfficialGPT2Decoder(512,6,8,0.15,32,train=True)
        self.policy_head=GMMHead(512,7,num_modes=5,min_std=1e-4)
    def encoded(self,x):
        with torch.no_grad():
            return torch.cat([self.temporal_transformer(z.flatten(1,2))[:,-4,:] for z in x.split(16)])
net=Net().eval().requires_grad_(False)
def restore(p,h,pre=False):
    free()
    raw=load(p,h)['state_dict']
    sd={k[7:]:v for k,v in raw.items() if k.startswith(('module.temporal_transformer.','module.policy_head.'))}
    assert len(sd)==len(net.state_dict())==100
    if not pre:assert len(raw)==len(sd)
    net.load_state_dict(sd, strict=True)
    for k,v in net.state_dict().items():assert torch.equal(v,sd[k])
def getrows(key,t):
    folder=base/'shared'/key
    d=base/'cases'/(key+'_RA')
    manifest=d/'manifests'/('task%d.json'%t)
    assert sha(manifest)==js(d/'LOCK.json')['manifests/task%d.json'%t]
    rr={r['sample']:r for r in js(manifest)['rows'] if r['task']==t}
    meta=js(d/'INPUT.json')['labels'][str(t)]
    labs=load(folder/('labels%d.pth'%t),meta['sha256'])
    assert len(rr)==len(labs)
    ids=sorted(rr)
    valid=np.array([rr[n]['bc_valid'] for n in ids],bool)
    feat=[]; act=[]
    for n in ids:
        assert labs[n]['sample_sha256']==rr[n]['sha256'] and labs[n]['bc_valid']==rr[n]['bc_valid']
        p=folder/'features'/str(t)/n
        obj=load(p,rr[n]['sha256'])
        feat.append(obj['feature'][0])
        act.append(obj['actions'][0,-1])
    X=torch.stack(feat)
    Y=torch.stack(act)
    idx=np.flatnonzero(valid)
    nxt=torch.from_numpy(np.stack([labs[ids[j]]['next_action'] for j in idx])).float()
    assert torch.isfinite(X).all() and torch.isfinite(Y).all() and torch.isfinite(nxt).all()
    return ids,idx,X,Y,nxt
def density(key,t,ids,idx,X,Y):
    # Original calibrated distance, restricted to the valid population targeted by EX.
    info=js(base/'shared'/key/('selection%d.json'%t))
    frozen=js(base/'refs'/key/'selectors.json')[str(t)]
    opt=info['original_selection']
    v=X[idx,:,1:3,:].numpy().astype(float)
    v=(v/np.linalg.norm(v,axis=-1,keepdims=True)).reshape(len(idx),-1)
    a=Y[idx].numpy().astype(float)/np.array(opt['action_scale'])
    dst=np.empty((len(idx),len(idx)))
    for i in range(0,len(idx),96):
        x=np.maximum(0,1-v[i:i+96]@v.T/16)
        y=np.sqrt(np.mean((a[i:i+96,None,:]-a[None,:,:])**2,axis=-1))
        dst[i:i+96]=.5*x/opt['visual_scale']+.5*y/opt['action_distance_scale']
    np.fill_diagonal(dst,np.inf)
    scores=np.partition(dst,19,axis=1)
    order={k:np.argsort(scores[:,k-1],kind='stable')for k in (5,10,20)}
    np.fill_diagonal(dst,0.)
    members={}
    for sel,f in [('KCenter','original_ids'),('RA','selected_ids'),('Random','random_draw_ids')]:
        pool=set(frozen[f])
        assert len(pool)==info['quota']
        mp=base/'cases'/(key+'_'+sel)/'manifests/task9.json'
        assert sha(mp)==js(mp.parent.parent/'LOCK.json')['manifests/task9.json']
        assert pool=={r['sample'] for r in js(mp)['rows'] if r['task']==t}
        take=np.array([ids[j] in pool for j in idx])
        members[sel]=take
        stats={}
        for k,r in order.items():
            q=len(r)//4
            for name,part in [('dense',r[:q]),('sparse',r[-q:])]:
                stats[name+str(k)]=float(100*take[part].mean())
        near=dst[:,take].min(axis=1)
        emit(kind='density',case=key,task=t,sel=sel,quota=len(pool),n=len(idx),used=int(take.sum()),
             mean_dist=float(near.mean()),radius=float(near.max()),**stats)
    return members
def gradient_test(suite,x,cur,nxt):
    # Same valid observations, same model, both targets. Norm for one window before any reduction.
    h=net.encoded(x).requires_grad_()
    def g(y):
        nll=-net.policy_head(h).log_prob(y)
        return torch.autograd.grad(nll.sum(),h)[0]
    a,b=g(cur),g(nxt)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return (a.norm(dim=1),b.norm(dim=1))
def run(key):
    free()
    suite,seed=key.split('_')
    d=base/'cases'/(key+'_RA')
    pre=Path(js(d/'resolved_random.json')['pretrain'])
    init=js(d/'INITIAL_A.json')['official_cp_sha256']
    restore(pre,init,True)
    samples=[]; targets=[]
    for t in (6,7,8):
        ids,idx,x,y,z=getrows(key,t)
        members=density(key,t,ids,idx,x,y)
        # Fixed filenames, independent of outcomes and membership. Same rows for all selectors.
        sample=sorted(range(len(idx)),key=lambda j:hashlib.sha256(('probe-v1/%d/'%t+ids[idx[j]]).encode()).digest())[:192]
        targets.append(z)
        samples.append((x[idx[sample]],y[idx[sample]],z[sample],{s:v[sample] for s,v in members.items()}))
        del x,y,z
    xs=torch.cat([z[0] for z in samples])
    ys=torch.cat([z[2] for z in samples])
    raw=torch.cat([z[1] for z in samples])
    for position,(x,y,z,_) in enumerate(samples,6):
        a,b=gradient_test(suite,x,y,z)
        emit(kind='label',case=key,task=position,n=len(a),original=mean(a),aligned=mean(b),
             fraction_larger=mean((b>a).float()),sha=init)
    groups=[(0,3),(3,6),(6,7)]
    ref=torch.cat(targets)
    scales=torch.stack([ref[:,i:j].square().mean().clamp_min(.01) for i,j in groups])
    for sel,root in paths.items():
        if suite=='OBJECT' and sel=='KCenter':continue
        for ex in (0,1):
            r=root if ex else base
            tag=key+'_'+sel
            cpu=js(r/'cases'/tag/'FINAL_CPU.json')
            assert cpu['status']=='PASS_CPU_CASE_RECONSTRUCTION'
            h=cpu['checkpoints']['9']['sha256']
            restore(r/'models'/tag/'stage9.pth',h)
            with torch.no_grad():
                hidden=net.encoded(xs)
                mu,sd,logits=net.policy_head.forward_fn(hidden)
                cost=sum(((mu[:,:,i:j]-ys[:,None,i:j]).square()+sd[:,:,i:j].square()).mean(-1)/scales[g] for g,(i,j)in enumerate(groups))
                pick=logits.argmax(-1)
                delta=cost[torch.arange(len(pick)),pick]
                best=cost.min(-1).values
                ok=pick==cost.argmin(-1)
                assert torch.isfinite(cost).all()
                for i,(_,_,_,m) in enumerate(samples):
                    ix=slice(i*192,(i+1)*192)
                    outside=~(m['RA']|m['KCenter']|m['Random'])
                    metrics={}
                    if outside.any():
                        metrics=dict(outside_cost=mean(delta[ix][outside]),outside_hit=mean(ok[ix][outside]))
                    emit(kind='route',case=key,sel=sel,ex=ex,task=6+i,n=192,
                         selected_cost=mean(delta[ix]),regret=mean(delta[ix]-best[ix]),
                         hit=mean(ok[ix]),outside=int(outside.sum()),sha=h,**metrics)
            gc.collect()
if __name__=='__main__':
    for suite in ('GOAL','OBJECT'):
        for seed in (41,42,43):
            run('%s_%d'%(suite,seed))

