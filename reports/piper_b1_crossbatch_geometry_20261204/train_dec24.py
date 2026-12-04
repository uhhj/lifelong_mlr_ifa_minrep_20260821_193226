"""Train an isolated December-only diagnostic B1 ODE from ImageNet initialization."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def save_json(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)


def train(work, out, epochs, micro):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    native=work/'offline_diagnostics/b1_native_roi_imagenet74_20261203'
    sys.path[:0]=[str(native),str(native/'code')]
    from spatial74_policy import build_spatial_policy
    cache=native/'ode_cache'
    meta=json.loads((cache/'metadata.json').read_bytes())
    episodes=[e for e in meta['episodes'] if e['id'].startswith('20261202_')]
    assert len(episodes)==24 and len({e['id'] for e in episodes})==24
    indices=np.concatenate([np.arange(e['start'],e['stop']) for e in episodes])
    start=np.concatenate([np.full(e['stop']-e['start'],e['start']) for e in episodes])
    end=np.concatenate([np.full(e['stop']-e['start'],e['stop']-1) for e in episodes])
    arrays={k:np.load(cache/(k+'.npy'),mmap_mode='r') for k in ('head_camera','wrist_camera','state','command','action')}
    with np.load(native/'supervision.npz') as file:
        labels={k:file[k] for k in file.files}
    def stats(a):
        return {k:fn(a,axis=0).tolist() for k,fn in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]}
    step=np.concatenate([np.diff(arrays['command'][e['start']:e['stop']],axis=0) for e in episodes])
    normalization={'agent_pos':stats(arrays['state'][indices]),'action':stats(np.vstack([
        arrays['command'][indices],arrays['action'][[e['start'] for e in episodes]]])) ,
        'perturb_std':np.maximum(3*np.median(np.abs(step),axis=0),[.005]*6+[.5]).tolist()}
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).cuda()
    def batch(local):
        original=indices[local]
        h=np.maximum(original[:,None]+np.arange(-7,1),start[local,None])
        f=np.minimum(original[:,None]+np.arange(8),end[local,None])
        obs={'agent_pos':tensor(arrays['state'][original,None,:])}
        for name,arr in [('overhead','head_camera'),('wrist','wrist_camera')]:
            obs[name]=tensor(arrays[arr][h]).float().div_(255)
        sp={k:tensor(labels[k][h]) for k in ('overhead_uv','overhead_valid','wrist_gap','wrist_valid','wrist_reviewed')}
        axis=tensor(labels['critical_axis'][original])
        sp.update(grip_valid=tensor(labels['grip_valid'][f]),critical_axis=axis,
            critical_valid=axis.abs().any(-1),future_valid=tensor(original[:,None]+np.arange(8)<=end[local,None]))
        return dict(obs=obs,action=tensor(np.concatenate([arrays['action'][h], arrays['command'][f]],axis=1)),spatial=sp)
    cfg=json.loads((native/'run/protocol.json').read_bytes())['config']
    effective=16
    cfg.update(epochs=epochs,batch_size=effective,warmup=100,cosine_schedule_epochs=epochs,
               spatial_variant='December 24 only, native ROI and ImageNet dual ResNet18')
    label_digest=hashlib.sha256()
    for k in sorted(labels):
        label_digest.update(k.encode());label_digest.update(labels[k][indices].tobytes())
    cfg['spatial_supervision_sha256']=label_digest.hexdigest()
    model=build_spatial_policy(normalization,cfg).cuda().to(memory_format=torch.channels_last).train()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    active=[p for p in model.parameters() if p.requires_grad]
    average=[p for p,q in zip(ema.parameters(),model.parameters()) if q.requires_grad]
    opt=torch.optim.AdamW(active,lr=1e-4,betas=(.95,.999),weight_decay=1e-6,fused=True)
    progress=out/'progress.json'
    manifest=dict(ids=[e['id'] for e in episodes],samples=len(indices),validation_episodes=0,
                  initialization='ImageNet V1 visual parameters; fresh ODE and heads',config=cfg,microbatch=micro)
    save_json(out/'manifest.json',manifest)
    steps=math.ceil(len(indices)/effective)
    tick=time.monotonic(); count=0; history=[]
    for epoch in range(1,epochs+1):
        order=np.random.default_rng(42+epoch).permutation(len(indices))
        epoch_loss=0.
        for j in range(0,len(order),effective):
            group=order[j:j+effective]
            lr=1e-4*min((count+1)/cfg['warmup'],1.)*(.25+.75*(1+math.cos(math.pi*count/(epochs*steps)))/2)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            for k in range(0,len(group),micro):
                idx=group[k:k+micro]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=model.loss_terms(batch(idx))['total']
                (loss*(len(idx)/len(group))).backward()
                epoch_loss+=float(loss.detach())*len(idx)
            norm=torch.nn.utils.clip_grad_norm_(active,float('inf'),error_if_nonfinite=True)
            opt.step()
            rate=min(.9999,1-(1+max(0,count-1))**(-.75))
            with torch.no_grad(): torch._foreach_lerp_(average,active,1-rate)
            count+=1
            if count==1 or count%40==0:
                save_json(progress,dict(epoch=epoch,step=count,total=steps*epochs,elapsed=time.monotonic()-tick,lr=lr))
        history.append(epoch_loss/len(indices))
        save_json(out/'loss.json',history)
    ck=out/'diagnostic.pt'
    tmp=ck.with_suffix('.partial')
    torch.save(dict(ema=ema.state_dict(),config=cfg,stats=normalization,epoch=epochs,step=count),tmp)
    os.replace(tmp,ck)
    save_json(progress,dict(completed=True,steps=count,epochs=epochs,rows=len(indices),
                           elapsed=time.monotonic()-tick,epoch_mean_loss=history,
                           sha256=hashlib.sha256(ck.read_bytes()).hexdigest()))


if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
