"""Paired offline eight-target replay at held-out, natural observations only."""
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import torch


def read(p):
    return json.loads(p.read_bytes())


def direction(f,s):
    if abs(f)>=abs(s):
        return 'far' if f>=0 else 'near'
    return 'left' if s>=0 else 'right'


def run(work,out):
    d=work/'offline_diagnostics'
    weak=d/'b1_reduced_proprio74_20261203'
    native=d/'b1_native_roi_imagenet74_20261203'
    sys.path[:0]=[str(native),str(weak),str(d/'b1_vision_contrasts_20261124')]
    from native_view import overhead_chw
    from placement_replay import policy
    from assess import reviewed
    g=read(out/'geometry.json')
    c=np.array(g['center']['10']['xy_mm']); r=c/np.linalg.norm(c)
    basis=np.stack([r,[-r[1],r[0]]],axis=1)
    models={}
    hashes={}
    for name,folder in (('weak',weak),('native',native)):
        model,fk,h=policy(folder,name+'_domain')
        assert h==read(native/'results.json')['checkpoint_sha256' if name=='native' else 'comparison_sha256']
        models[name]=model
        hashes[name]=h
    def xyz(q):
        return fk(torch.as_tensor(q,device='cuda',dtype=torch.float32),models['weak'].flange_tip).detach().cpu().numpy()
    assert torch.equal(models['weak'].flange_tip,models['native'].flange_tip)
    cached=torch.load(weak/'private_placement_inputs.pt',weights_only=True,map_location='cpu')['cases']
    train_ids={k['id'] for k in g['train']}
    targets={k['id']:k for k in g['holdout'] if min(k['margin_mm'],k['margin_alt_mm'])>=0}
    episodes=reviewed(work,d/'b1_vision_contrasts_20261124')
    earlier={p['id']:p for p in g['separate_nov20'] if min(p['margin_mm'],p['margin_alt_mm'])>=0}
    earlier_meta=read(d/'b1-fused.A2UiSgaj/archive.json')['episodes']
    for key,p in earlier.items():
        folder=work/'recordings'/key
        raw=(folder/'alignment.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==earlier_meta[key]['alignment_sha256']
        assert p['close']==earlier_meta[key]['close_frame']
        seq=[json.loads(v) for v in raw.splitlines()]
        def vector(source):
            return np.asarray([v[source]['joints_rad']+[v[source]['gripper_mm']] if v.get(source) else [np.nan]*7 for v in seq],dtype=np.float32)
        episodes.append(dict(episode=key,close=p['close'],train=False,first=0,folder=folder,q=vector('feedback'),cmd=vector('target')))
    targets.update(earlier)
    obs_rows=[]
    n_cache=0
    for row in episodes:
        key=row['episode']
        if key not in targets: continue
        assert not row['train'] and key not in train_ids
        rec=targets[key];goal=np.array(rec['xy_mm']);q=row['q'];cmd=row['cmd'];k=row['close']
        pp=row['folder']/'episode0/camera/color'
        cams={role:sorted((pp/role).glob('*.jpg'),key=lambda p:Decimal(p.stem))[row['first']:] for role in ('wrist','overhead')}
        assert len(q)==len(cmd)==len(cams['wrist'])==len(cams['overhead'])
        xy=(goal-c)@basis
        loc=direction(*xy)
        # Main historical start plus three nonoverlapping eight-step windows.
        for gap in (18,24,16,8):
            t=k-gap
            if t<7 or t+7>=k: continue
            assert np.isfinite(q[t-7:t+8]).all() and np.isfinite(cmd[t:t+8]).all()
            small={};orig={}
            for role,files in cams.items():
                ims=[cv2.imread(str(p)) for p in files[t-7:t+1]]
                assert all(i.shape==(480,640,3) for i in ims)
                pixels=[cv2.resize(cv2.copyMakeBorder(im,80,80,0,0,cv2.BORDER_CONSTANT),(128,128),
                                   interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1) for im in ims]
                small[role]=torch.as_tensor(np.stack(pixels),device='cuda').unsqueeze(0).float()/255
                if role=='overhead':
                    orig[role]=torch.as_tensor(np.stack([overhead_chw(im) for im in ims]),device='cuda').unsqueeze(0).float()/255
            state=torch.as_tensor(q[t-7:t+1],device='cuda').unsqueeze(0)
            if gap==18 and key in cached:
                ref=cached[key]['obs']
                for role,im in small.items():assert torch.equal(im.cpu(),ref[role])
                assert torch.equal(state.cpu(),ref['agent_pos'])
                n_cache+=1
            ref_goal=xyz(q[t+7])[:2]; cmd_goal=xyz(cmd[t+7])[:2]
            start=xyz(q[t])[:2]
            expert_move=(ref_goal-start)@basis
            command_move=(cmd_goal-start)@basis
            metrics={}
            for name,m in models.items():
                obs=dict(agent_pos=state,**small)
                if name=='native':obs.update(orig)
                zero=torch.zeros((1,7),device='cuda')
                pred=m.predict_action(obs,a0=state[:,-1],eps=zero)['action']
                assert pred.shape==(1,8,7)
                endpoint=xyz(pred[0,-1])[:2]
                metrics[name]=dict(feedback_error_mm=((endpoint-ref_goal)@basis).tolist(),
                                   target_error_mm=((endpoint-cmd_goal)@basis).tolist(),
                                   progress_mm=((endpoint-start)@basis).tolist(),
                                   to_block_mm=float(np.linalg.norm(endpoint-goal)))
            obs_rows.append(dict(id=key,sector=loc,gap=gap,margin_mm=rec['margin_mm'],
                expert_motion_mm=expert_move.tolist(), expert_target_motion_mm=command_move.tolist(),
                expert_motion_direction=direction(*expert_move), model=metrics))
    assert {r['id'] for r in obs_rows if r['gap']==18}==set(targets)
    assert n_cache==sum(ep in cached for ep in targets)
    # Equal weight per episode, including in the multi-window diagnostic.
    def group(rs):
        episodes=sorted({p['id'] for p in rs})
        result={'episodes':len(episodes),'windows':len(rs)}
        if not episodes:return result
        med=lambda x:np.median(x,axis=0)
        for mod in models:
            records={}
            for k in ('feedback_error_mm','target_error_mm','progress_mm'):
                arr=[np.array([v['model'][mod][k] for v in rs if v['id']==key]) for key in episodes]
                records[k]={'signed':med([med(x) for x in arr]).tolist(),'absolute':med([med(abs(x)) for x in arr]).tolist()}
            result[mod]=records
        return result
    single=[r for r in obs_rows if r['gap']==18 and r['id'] not in earlier]
    multi=[r for r in obs_rows if r['gap']!=18 and r['id'] not in earlier]
    roll={}
    for label,rr in [('close_minus_18',single),('nonoverlap_last_24',multi),('interior_5mm',[r for r in single if r['margin_mm']>=5])]:
        roll[label]={'all':group(rr), **{s:group([r for r in rr if r['sector']==s]) for s in ('near','far','left','right')}}
    # Additional group by actual expert movement direction, excluding sub-3mm motion.
    roll['motion_last_24']={s:group([r for r in multi if np.linalg.norm(r['expert_motion_mm'])>=3
                                  and r['expert_motion_direction']==s]) for s in ('near','far','left','right')}
    roll['separate_nov20']={r['id']:{'sector':r['sector'],'metrics':group([r])} for r in obs_rows if r['id'] in earlier and r['gap']==18}
    data={'weights_sha256':hashes,'checked_prior_cache':n_cache,'table_basis_columns':basis.tolist(),
          'windows':obs_rows,'metrics':roll}
    (out/'replay.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for s,v in roll['close_minus_18'].items():
        print(s,v['episodes'],[(m,v[m]['feedback_error_mm']) for m in models] if v['episodes'] else [])
    print('motion',[(k,v['episodes']) for k,v in roll['motion_last_24'].items()])

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    with torch.inference_mode():
        run(*map(Path,sys.argv[1:3]))
