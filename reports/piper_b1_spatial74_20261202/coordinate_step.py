"""Probe a frozen policy by changing only its wood-minus-jaws input on archived approach frames."""
import hashlib
import json
from pathlib import Path
from statistics import mean,median
import sys


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def summary(document, outcomes):
    rows=document['directed']
    pairs=sorted({tuple(r['pair']) for r in rows})
    assert len(rows)==32 and len(pairs)==16
    by_pair={p:[r for r in rows if tuple(r['pair'])==p] for p in pairs}
    assert all(len(s)==2 and {r['recipient'] for r in s}==set(p) for p,s in by_pair.items())
    probes={}
    for key in ('actual_image_swap','half','full','opposite'):
        vals=[mean(r[key] for r in s) for s in by_pair.values()]
        probes[key]=dict(median_mm=median(vals),over_1_mm=sum(v>1 for v in vals),under_minus_1_mm=sum(v < -1 for v in vals))
    natural=[r for r in outcomes['windows'] if r['phase']=='correct']
    assert len(natural)==183
    progress={}
    for key, kept in [('all',natural),('expert_at_least_5mm',[r for r in natural if r['expert'][1]>=5])]:
        progress[key]=dict(windows=len(kept),episodes=len({r['episode'] for r in kept}),
             expert_mm=median(r['expert'][1] for r in kept),policy_mm=median(r['spatial'][1] for r in kept),
             policy_farther=sum(r['spatial'][1]<0 for r in kept))
    return dict(probes=probes,natural=progress,
                separation_range_mm=[min(r['separation_mm'] for r in rows),max(r['separation_mm'] for r in rows)],
                baseline_max_difference_mm=max(r['baseline_error'] for r in rows))


def run(root,work):
    import numpy as np
    import torch
    from replay_after_training import replay_args
    args=replay_args(work)
    sys.argv=['coordinate_step.py',*map(str,args)]
    sys.path.insert(0,str(args[6]))
    import inputs as archive
    from spatial_policy import build_spatial_policy
    ref=read(root/'episode_outcomes.json')
    cp=root/'run/epoch_50.pt'
    checkpoint=sha(cp)
    assert checkpoint==ref['identity']['candidate_sha256']=='2985d4582e076d6c7ebc6b49fee5528bb6f64571ce49a8b2aa71eb8015d3610e'
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    old,station,_=archive.init()
    del old
    m=build_spatial_policy(saved['stats'],saved['config'])
    m.load_state_dict(saved['ema'],strict=True)
    m=m.cuda().eval()
    del saved
    geometry=read(work/'offline_diagnostics/b1_vision_contrasts_20261124/final.json')['geometry']
    inv_map=np.linalg.inv(np.asarray(geometry['table_map'])[:2])
    archive_obs={}
    for ep,rec in archive.subjects('regression'):
        t=rec['close']-18
        assert t>=7
        frames,_,_,_=archive.episode_arrays(rec,t+1)
        item=frames.batch(torch.tensor([t],device='cuda'))
        archive_obs[ep]=(item['obs'],item['action'][:,7],rec['visual_goal'])
        del frames
    reference={(r['recipient'],r['donor']):r['spatial'] for r in ref['swaps'] if r['view']=='overhead'}
    def endpoint(obs,anchor,normalized_offset=None):
        def override(module,args):
            x=args[0]
            assert x.shape==(1,48)
            shifted=x.reshape(1,8,6).clone()
            shifted[...,:2] += x.new_tensor(normalized_offset)
            return (shifted.reshape_as(x),)
        hook=m.geometry_condition.register_forward_pre_hook(override) if normalized_offset is not None else None
        try:
            plan=m.predict_action(obs,a0=anchor,eps=torch.zeros_like(anchor))['action']
        finally:
            if hook is not None:
                hook.remove()
        endpoint_q=plan[0,-1].detach().cpu().numpy()
        return archive.xyz(station,endpoint_q)[:2]
    directed=[]
    for pair in geometry['pairs']:
        for recipient,donor in (pair,pair[::-1]):
            obs,anchor,goal=archive_obs[recipient]
            other_obs,_,other_goal=archive_obs[donor]
            delta_mm=other_goal-goal
            unit=delta_mm/np.linalg.norm(delta_mm)
            # The affine map is native pixels -> tabletop mm. The encoder's relative feature is
            # (wood pixels - jaws pixels) / 16 in the input resized by a factor of five.
            shift=(delta_mm @ inv_map)/5./16.
            origin=endpoint(obs,anchor)
            assert np.linalg.norm(endpoint(obs,anchor,shift*0)-origin)<.001
            actual=float((endpoint(dict(obs,overhead=other_obs['overhead']),anchor)-origin)@unit)
            error=abs(actual-reference[(recipient,donor)])
            assert error<.02, error
            measures={key:float((endpoint(obs,anchor,scale*shift)-origin)@unit)
                      for key,scale in [('half',.5),('full',1),('opposite',-1)]}
            directed.append(dict(pair=pair,recipient=recipient,donor=donor,separation_mm=float(np.linalg.norm(delta_mm)),
                actual_image_swap=actual,baseline_error=error,**measures))
    result=dict(checkpoint_sha256=checkpoint,directed=directed)
    result['summary']=summary(result,ref)
    dest=root/'coordinate_step.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(dest)
    print(json.dumps(result['summary'],indent=2),flush=True)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    if sys.argv[1:]==['recompute']:
        result=read(root/'coordinate_step.json')
        assert summary(result,read(root/'episode_outcomes.json'))==result['summary']
        print('PASS paired projections and natural approach reduction')
    else:
        import torch
        with torch.inference_mode():
            run(root,Path(sys.argv[1]))
