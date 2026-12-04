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
from torch.utils.checkpoint import checkpoint


def save_json(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)


def memory_bounded_encoder(model, micro):
    """Chunk only the vision forward. Compute the masked losses over the full optimizer batch."""
    original=model.encode_spatial
    def encode(obs):
        count=len(obs['overhead'])
        if count<=micro:
            return original(obs)
        keys=tuple(obs)
        def part(*chunk):
            return original(dict(zip(keys,chunk)))
        pieces=[checkpoint(part,*(obs[key][start:start+micro] for key in keys),use_reentrant=False)
                for start in range(0,count,micro)]
        return (torch.cat([p[0] for p in pieces]),torch.cat([p[1] for p in pieces]),
                {key:torch.cat([p[2][key] for p in pieces]) for key in pieces[0][2]})
    model.encode_spatial=encode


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
    selected=json.loads((out/'training_selection.json').read_bytes())['ids']
    episodes=[e for e in meta['episodes'] if e['id'] in selected]
    assert selected==[e['id'] for e in episodes] and all(x.startswith('20261202_') for x in selected)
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
    effective=32
    schedule_steps=50400
    milestones={800,3000,6000,10000,25200}
    cfg.update(epochs=epochs,batch_size=effective,warmup=500,cosine_schedule_updates=schedule_steps,
               spatial_variant='December 24 only, native ROI and ImageNet dual ResNet18')
    label_digest=hashlib.sha256()
    for k in sorted(labels):
        label_digest.update(k.encode());label_digest.update(labels[k][indices].tobytes())
    cfg['spatial_supervision_sha256']=label_digest.hexdigest()
    model=build_spatial_policy(normalization,cfg).cuda().to(memory_format=torch.channels_last).train()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    memory_bounded_encoder(model,micro)
    active=[p for p in model.parameters() if p.requires_grad]
    average=[p for p,q in zip(ema.parameters(),model.parameters()) if q.requires_grad]
    opt=torch.optim.AdamW(active,lr=1e-4,betas=(.95,.999),weight_decay=1e-6,fused=True)
    progress=out/'progress.json'
    manifest=dict(ids=[e['id'] for e in episodes],samples=len(indices),validation_episodes=0,
                  initialization='ImageNet V1 visual parameters; fresh ODE and heads',config=cfg,microbatch=micro)
    save_json(out/'manifest.json',manifest)
    steps=math.ceil(len(indices)/effective)
    assert steps==200 and epochs*steps==25200
    tick=time.monotonic(); count=0; history=[]; first_epoch=1; previous_elapsed=0.
    resume=out/'resume.pt'
    if resume.is_file():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        assert saved['ids']==selected and saved['config']==cfg
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        count=saved['step']; first_epoch=saved['epoch']+1
        history=saved['history']; previous_elapsed=saved['elapsed']
        del saved
    for epoch in range(first_epoch,epochs+1):
        order=torch.randperm(len(indices),device='cuda').cpu().numpy()
        epoch_loss=torch.zeros((),device='cuda')
        for j in range(0,len(order),effective):
            group=order[j:j+effective]
            factor=(count+1)/cfg['warmup'] if count<cfg['warmup'] else (1+math.cos(math.pi*(count-cfg['warmup'])/(schedule_steps-cfg['warmup'])))/2
            lr=cfg['lr']*factor
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model.loss_terms(batch(group))['total']
            loss.backward()
            epoch_loss+=loss.detach().float()*len(group)
            norm=torch.nn.utils.clip_grad_norm_(active,float('inf'),error_if_nonfinite=True)
            opt.step()
            rate=min(.9999,1-(1+max(0,count-1))**(-.75))
            with torch.no_grad(): torch._foreach_lerp_(average,active,1-rate)
            count+=1
            if count==1 or count%40==0:
                save_json(progress,dict(epoch=epoch,step=count,total=steps*epochs,elapsed=previous_elapsed+time.monotonic()-tick,lr=lr))
        history.append(float(epoch_loss)/len(indices))
        save_json(out/'loss.json',history)
        elapsed=previous_elapsed+time.monotonic()-tick
        if count in milestones:
            ck=out/f'ema_{count:05d}.pt'
            torch.save(dict(ema=ema.state_dict(),config=cfg,stats=normalization,epoch=epoch,step=count),ck.with_suffix('.partial'))
            os.replace(ck.with_suffix('.partial'),ck)
        if epoch%2==0 or count in milestones:
            torch.save(dict(ids=selected,config=cfg,model=model.state_dict(),ema=ema.state_dict(),
                       optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                       epoch=epoch,step=count,history=history,elapsed=elapsed),resume.with_suffix('.partial'))
            os.replace(resume.with_suffix('.partial'),resume)
    save_json(progress,dict(completed=True,step=count,epochs=epochs,rows=len(indices),elapsed=elapsed))


if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
