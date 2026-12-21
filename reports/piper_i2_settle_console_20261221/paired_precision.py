"""Isolate the demonstration feature cache, frozen arm experts and Settle-Held adapter.
No weights or example data leave the private offline directory.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np,torch
folder=Path(__file__).resolve().parent
bundle=folder.parent/'i2_settle_20261221'
sys.path.insert(0,str(bundle))
import verify_export as v
from motion_core import Experts
def frozen(h):return v.read(folder/h)
def delta(x,y):
    return np.abs(np.asarray(x)-np.asarray(y))
def maximum(x,y):return float(delta(x,y).max())
def summary(A,B):
    delta_xyz=np.linalg.norm(v.pos(A)-v.pos(B),axis=1)
    r=delta(A,B).max(1)
    return dict(n=len(A),max_rad=float(r.max()),max_deg=float(np.rad2deg(r.max())),
        max_mm=float(delta_xyz.max()),over_one_mm=int(sum(delta_xyz>1)),over_1urad=int(sum(r>1.e-6)),
        over_01deg=int(sum(r>np.deg2rad(.1))),worst=int(r.argmax()))
def extract(model,images,states):
    outputs=[]
    for j in range(0,len(states),256):
        a,b,z=model.pair(torch.as_tensor(images[j:j+256],device='cuda'),states[j:j+256])
        outputs.append((a,b,z.numpy()))
    return tuple(np.concatenate(z)for z in zip(*outputs))
def assess(model,b,p):
    geo=v.measure(v.arr(b['x']),v.bands(v.arr(b['wrist'])))
    z=v.chrono(model,b,geo)
    q=v.moves(b,z)
    return dict(arms=summary(q,p['axes']),geom=maximum(geo,p['geom']),
         width_errors=int(np.sum(v.WIDTH[v.arr(z['code'])]!=p['width'])),
         phase_errors=int(np.sum(v.arr(z['route'])!=p['stages'])),
         logits=maximum(z['raw'],p['logits']),mix=maximum(z['prob'],p['mix'])),q
@torch.inference_mode()
def diagnose():
    v.seed(231)
    src=folder/'native_val_private.npz';origin=folder/'oracle_private.npz'
    assert v.sha(src)==frozen('native_val.json')['private']
    assert v.sha(origin)==frozen('oracle.json')['digest']
    p=dict(np.load(src));ref=np.load(origin)
    b=v.frozen('val');net=v.Restored().eval()
    assert len(p['x'])==len(b['x'])==3408
    assert frozen('oracle.json')['candidate']==v.sha(bundle/'candidate.json')
    t=v.INC/'I2_val.pt'
    assert v.sha(t)==v.read(v.INC/'export.json')['I2_val']['sha256']
    f=v.load(t)
    archived=f['feature'][:,1:3].reshape(-1,1024)[f['index']].numpy()
    observed=p['visual'];tracked=delta(archived,observed).max(2)
    raw=delta(p['x'],b['x'])
    metrics=dict(input={k:float(raw[:,k:l].max())for k,l in [(0,1536),(1536,1542),(1542,2054),(2054,3078),(3078,4102),(4102,4158)]},
      stage=maximum(b['f'],p['f']),t=maximum(b['t'],p['t']),visual_max=float(tracked.max()),
      visual_rows=int((tracked.max(1)>0).sum()),visual_by_age=(tracked>0).sum(0).tolist(),
      cached=summary(ref['axes'],p['axes']))
    prior,y=assess(net,b,p)
    assert maximum(y,ref['axes'])<1.e-10
    metrics['frozen_reproduction']=prior
    print('initial',metrics,flush=True)
    model=Experts()
    q0=v.arr(b['x'][:,-56:]).reshape(-1,8,7)
    q1=p['x'][:,-56:].reshape(-1,8,7)
    st0,su0,z0=extract(model,archived,q0)
    print('control',maximum(st0,b['steady']),maximum(su0,b['sustain']),flush=True)
    st,su,z=extract(model,observed,q1)
    active=p['active']
    proposals=np.where(active[:,None],su,st)
    print('live adaptation',maximum(proposals,p['proposal']),maximum(z,p['x'][:,1542:2054]),flush=True)
    metrics['experts']=dict(steady_cache=maximum(st0,b['steady']),sustain_cache=maximum(su0,b['sustain']),
        old_temporal=maximum(z0,b['x'][:,1542:2054]),new_temporal=maximum(z,p['x'][:,1542:2054]),
        new_arms=summary(proposals,p['proposal']),steady_comparison=summary(st0,st),sustain_comparison=summary(su0,su),
        cached_arms=summary(np.where(active[:,None],su0,st0),p['proposal']))
    for k,h in [('cached_arms_live_context',dict(b,x=torch.from_numpy(p['x']),f=torch.from_numpy(p['f']),t=torch.from_numpy(p['t']))),
               ('live_arms_cached_context',dict(b,steady=torch.from_numpy(st),sustain=torch.from_numpy(su))),
               ('live_both',dict(b,steady=torch.from_numpy(st),sustain=torch.from_numpy(su),
                       x=torch.from_numpy(p['x']),f=torch.from_numpy(p['f']),t=torch.from_numpy(p['t'])))]:
        stats,pred=assess(net,h,p)
        metrics[k]=stats
        print(k,stats,flush=True)
    ii=np.where(delta(ref['axes'],p['axes']).max(1)>np.deg2rad(.1))[0]
    metrics['largest']=[dict(index=int(j),episode=int(b['ep'][j])+1,position=int(sum(b['ep'][:j]==b['ep'][j])),
                active=bool(active[j]),component=int(p['components'][j]),
                visual=float(tracked[j].max()),state=maximum(q0[j],q1[j]),temporal=maximum(z[j],z0[j]),
                mix=maximum(ref['p'][j],p['mix'][j]),sustain=float(p['mix'][j,2]),
                old_arm_delta=maximum(np.where(active[j],su0[j],st0[j]),p['proposal'][j]),
                index_axis=int(delta(ref['axes'][j],p['axes'][j]).argmax())+1)for j in ii[:18]]
    print('largest',metrics['largest'][:2],flush=True)
    metrics['source']=v.sha(Path(__file__))
    metrics['actions']=0
    out=folder/'paired_precision.json'
    if not out.exists():
        with out.open('x') as stream:json.dump(metrics,stream,indent=2)
    live=metrics['live_both']
    assert live['width_errors']==live['phase_errors']==0 and live['arms']['max_rad']<1.e-6
    assert live['mix']<1.e-4 and live['logits']<.002
    print('PASS',flush=True)
if __name__=='__main__':diagnose()
