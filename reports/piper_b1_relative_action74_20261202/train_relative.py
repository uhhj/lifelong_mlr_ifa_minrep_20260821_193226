"""Train the approach head on the 74-demo manifest. No evaluation records are loaded."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from relative_policy import RelativeApproach,encode

PARENT_SHA='2985d4582e076d6c7ebc6b49fee5528bb6f64571ce49a8b2aa71eb8015d3610e'
MANIFEST='7419b019b5efb4c6cd7ae2829a97d6ca5d1063178faa41b5533dec0c936e7205'
ROOT=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def write(p,value):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):
            h.update(part)
    return h.hexdigest()

def load_parent(parent):
    path=parent/'run/epoch_50.pt'
    assert sha(path)==PARENT_SHA and sha(parent/'manifest.json')==MANIFEST
    from spatial_policy import build_spatial_policy
    s=torch.load(path,map_location='cpu',weights_only=True)
    assert s['epoch']==50 and s['manifest_sha256']==MANIFEST
    base=build_spatial_policy(s['stats'],s['config'])
    base.load_state_dict(s['ema'],strict=True)
    return base.cuda().eval().requires_grad_(False)

def source_labels(work,frames,base,parent):
    from spatial_policy import tcp_mm
    meta=frames.meta
    assert meta['train_episodes']==74 and len(meta['episodes'])==74 and meta['val_episodes']==0
    pts=tcp_mm(frames.x['state'],base.flange_tip).cpu().numpy()
    state=frames.x['state'][:,6].cpu().numpy(); command=frames.x['command'][:,6].cpu().numpy()
    stamps=np.load(parent/'ode_cache/stamps_ns.npy')
    critical=np.load(parent/'supervision.npz')['critical_axis']
    points={r['episode']:r for r in read(work/'offline_diagnostics/b1_vision_contrasts_20261124/points.json') if r['train']}
    ids=[];targets=[];goals=[];labels=[];groups=[];weights=[];key=[]
    axes=np.asarray(read(work/'offline_diagnostics/b1_direction_sampling_20261129/coverage.json')['axes_base_xy'])
    for i,ep in enumerate(meta['episodes']):
        b,e=ep['start'],ep['stop']
        grip=command[b:e]
        crossings=np.flatnonzero((grip[:-1]>55)&(grip[1:]<=55))+1
        if len(crossings):
            close=int(crossings[0])
            contact=next(j for j in range(max(0,close-6),e-b-2) if np.all(state[b+j:b+j+3]<=49))
        else:
            contact=points[ep['id']]['contact']
            close=next(j for j in range(contact+1) if grip[j]<grip[0]-2.)
        for t in range(b+7,e-8):
            dt=np.diff(stamps[t-7:t+9])
            if np.any((dt<=0)|(dt>70_000_000)):continue
            # Exclude eight-step targets straddling the first close from head fitting.
            if t < b+close <= t+8:continue
            dx=pts[t+1:t+9,:2]-pts[t,:2]
            correction=bool(np.any(critical[t,:2]))
            projected=axes@dx[-1]
            axis=int(np.argmax(np.abs(projected)))
            sector=2*axis+int(projected[axis]>0)
            ids.append(t);targets.append(dx);goals.append(pts[b+contact,:2]);labels.append(t<b+close)
            groups.append(i);weights.append(correction);key.append(sector)
    group=np.array(groups); pre=np.array(labels); critical=np.array(weights);key=np.array(key)
    assert len(set(group))==74 and all(np.any(pre[group==i]) for i in range(74))
    freq=np.bincount(key[critical],minlength=4)
    assert np.all(freq>0)
    weight=np.ones(len(group))
    weight[critical]=3*freq.mean()/freq[key[critical]]
    # Equal demonstration contribution, including shorter retakes.
    weight*=len(group)/(74*np.bincount(group)[group])
    result=dict(target=np.array(targets),goal=np.array(goals),pre=pre,group=group,weight=weight,critical=critical)
    return np.array(ids),{k:torch.as_tensor(v,device='cuda') for k,v in result.items()}

def fit_table(uv,goal,pre,group,prior):
    # Equal total weight per training demonstration; Huber fit with a slope prior in native pixels.
    x=uv[pre].cpu().numpy().astype(float);y=goal[pre].cpu().numpy().astype(float);g=group[pre].cpu().numpy()
    center=x.mean(0);design=np.c_[(x-center)/35.,np.ones(len(x))]
    prior=np.asarray(prior)
    coef=np.vstack([prior[:2]*35.,center@prior[:2]+prior[2]])
    target=coef.copy()
    base=1/np.bincount(g)[g]
    reg=np.diag([4.,4.,.1])
    for _ in range(12):
        err=np.linalg.norm(design@coef-y,axis=1)
        w=base*np.minimum(1.,8./np.maximum(err,1e-6))
        coef=np.linalg.solve(design.T@(w[:,None]*design)+reg,design.T@(w[:,None]*y)+reg@target)
    slopes=coef[:2]/35.
    return np.vstack([slopes,coef[2]-center@slopes])

def train(work):
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    parent=work/'offline_diagnostics/b1_spatial74_20261202'
    sys.path[:0]=[str(parent),str(parent/'code')]
    import train_task
    base=load_parent(parent)
    frames=train_task.TrainingFrames(parent/'ode_cache','B1')
    idx,y=source_labels(work,frames,base,parent)
    print('training cache',len(idx),'from',len(frames.meta['episodes']),'episodes',flush=True)
    parts={}
    with torch.no_grad():
        for i in range(0,len(idx),32):
            batch=frames.batch(torch.tensor(idx[i:i+32],device='cuda'))
            values=encode(base,batch['obs'],batch['action'][:,7])
            for k,v in values.items():
                if k!='plan':parts.setdefault(k,[]).append(v)
            if i%3200==0:print('encoded',i,flush=True)
        features={k:torch.cat(s) for k,s in parts.items()}
    del frames,base,parts
    table=fit_table(features['uv'],y['goal'],y['pre'],y['group'],
                    read(work/'offline_diagnostics/b1_vision_contrasts_20261124/geometry.json')['table_map'])
    head=RelativeApproach().cuda()
    head.table.copy_(head.table.new_tensor(table))
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00005)
    history=[]
    for epoch in range(50):
        losses=[]
        for j in torch.randperm(len(idx),device='cuda').split(128):
            f={k:v[j] for k,v in features.items()}
            pred,phase,local=head(f)
            pre=y['pre'][j]
            baseline=f['baseline'][:,:,:2]
            target=torch.where(pre[:,None,None],y['target'][j],baseline)
            def trajectory_loss(truth,guess):
                loss=F.smooth_l1_loss(guess/6.,truth/6.,reduction='none')
                return .5*loss.mean((1,2))+.5*loss[:,-1].mean(1)
            main=trajectory_loss(target,pred)
            auxiliary=trajectory_loss(y['target'][j],local)*pre
            vec=y['target'][j,-1];norm=vec.norm(dim=1)
            signed=(pred[:,-1]*vec).sum(1)/norm.clamp_min(1.)
            direction=F.relu(torch.minimum(norm,torch.full_like(norm,4.))-signed)/6.
            w=y['weight'][j].float()
            loss=((main+.3*auxiliary+.25*direction*y['critical'][j])*w).sum()/w.sum()
            loss+=.35*F.binary_cross_entropy_with_logits(phase,pre.float())
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach()))
        sched.step()
        history.append(float(np.mean(losses)))
        if (epoch+1)%10==0:print('epoch',epoch+1,history[-1],flush=True)
    tmp=ROOT/'relative.partial'
    torch.save(dict(state=head.state_dict(),parent_sha256=PARENT_SHA,manifest_sha256=MANIFEST,epoch=50),tmp)
    tmp.replace(ROOT/'relative.pt')
    write(ROOT/'fit.json',dict(train_episodes=74,source_frames=16126,usable_windows=len(idx),
         preclose_windows=int(y['pre'].sum()),critical_windows=int(y['critical'].sum()),
         validation_episodes=0,epochs=50,batch_size=128,seed=42,loss=history,
         optimizer_updates=50*((len(idx)+127)//128),parent_sha256=PARENT_SHA,manifest_sha256=MANIFEST,
         head_sha256=sha(ROOT/'relative.pt'),train_ids=sorted(read(parent/'coverage.json')['episodes'])))

if __name__=='__main__':
    train(Path(sys.argv[1]))
