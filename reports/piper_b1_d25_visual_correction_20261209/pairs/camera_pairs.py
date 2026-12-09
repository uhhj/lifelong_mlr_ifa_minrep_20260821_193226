"""Test how the installed B1 D25 responds to single- and dual-view exchanges."""
from itertools import permutations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

station,run,output=map(Path,sys.argv[1:4])
sys.path[:0]=[str(station),str(run/'code')]
import runner
import b1eval as evaluation
from i1_eef_ik import fk
project=run.parent
sys.path.insert(0,str(project/'i1_ode_v3_bc_20261207/code'))
from evaluate_v3 import wrist_left

KEY='B1-Train50-D25-20261209'
MODES={'unchanged':(), 'wrist':(1,), 'overhead':(0,), 'both':(0,1)}
GROUPS=('密集摆位','多摆位','纠偏')
def read(p):return json.loads(p.read_bytes())
def save(n,x):(output/n).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def median(v):return round(float(np.median(v)),6) if v else None

def stats(rows,mode):
    valid=[r for r in rows if r['expected'] is not None]
    v=np.array([r['changes'][mode]['toward_mm'] for r in valid],dtype=float)
    count=lambda mask:int(mask.sum())
    episodes_with_results=sorted({r['receiver'] for r in valid})
    donors=sorted({r['donor'] for r in valid})
    a=[r['changes'][mode]['displacement_3d_mm'] for r in rows]
    return dict(pairs=len(rows),scored=len(v),receivers=episodes_with_results,donors=donors,
                toward=count(v>1),away=count(v< -1),within1=count(np.abs(v)<=1),median_toward_mm=median(v.tolist()),
                all_pair_median_3d_mm=median(a))

def all_modes(rows):return {m:stats(rows,m) for m in MODES}

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    policy=runner.load_policy(runner.PROFILES[KEY])
    assert policy.relative_tool
    cache=evaluation.Cache(run/'cache')
    episodes=cache.episodes('test')
    camera=read(station/'wrist_camera.json')
    rows=[];ep_records={};eligible={}
    for t in (0,8,16,24,32):
        entries=[]
        for e in episodes:
            i=e['ep']['start']+t
            if i not in e['bases']:continue
            h,q,prev=evaluation.vectors(cache,e,[i])
            ep=e['ep'];rank=ep['reverse_rank']
            entries.append((rank,ep['group'],h[0],q[0],prev[0]))
            ep_records[rank]=dict(rank=rank,episode=ep['episode_id'],group=ep['group'])
        eligible[t]=[r[0] for r in entries]
        if len(entries)<2:continue
        h,q,prev=[np.stack([x[j] for x in entries]) for j in (2,3,4)]
        offset=[evaluation.wrist_offset(s[-1,1]) for s in h]
        axis=np.stack([wrist_left(s[:6].astype(float),camera) for s in q])
        assert np.allclose(np.linalg.norm(axis,axis=1),1)
        def endpoints(images,state,previous):
            joint=policy.predict_raw(policy.model,images,state,previous)
            return fk(joint[:,-1,:6])[0]
        baseline=endpoints(h,q,prev)
        pairs=list(permutations(range(len(entries)),2))
        for start in range(0,len(pairs),len(entries)):
            source,donor=np.array(pairs[start:start+len(entries)]).T
            batch=[]
            for a,b in zip(source,donor):
                oa,ob=offset[a],offset[b]
                difference=None if oa is None or ob is None else float(ob-oa)
                direction=None if difference is None or abs(difference)<5 else ('left' if difference<0 else 'right')
                batch.append(dict(frame=t,receiver=entries[a][0],donor=entries[b][0],receiver_group=entries[a][1],donor_group=entries[b][1],
                                  receiver_offset_px=oa,donor_offset_px=ob,offset_change_px=difference,expected=direction,
                                  receiver_donor_joint_delta_deg=float(np.linalg.norm(np.rad2deg(q[a,:6]-q[b,:6]))),changes={}))
            for mode,views in MODES.items():
                new=h[source].copy()
                for view in views:new[:,:,view]=h[donor,:,view]
                changed=endpoints(new,q[source],prev[source])-baseline[source]
                for a,delta,row in zip(source,changed,batch):
                    toward=float(delta[:2]@axis[a])
                    row['changes'][mode]=dict(wrist_left_mm=toward,
                        toward_mm=(None if row['expected'] is None else toward if row['expected']=='left' else -toward),
                        displacement_3d_mm=float(np.linalg.norm(delta)))
            rows.extend(batch)
        print('frame',t,'eligible',len(entries),'pairs',len(pairs),flush=True)
    assert len(rows)==len({(r['frame'],r['receiver'],r['donor']) for r in rows})==212
    scores=all_modes(rows)
    expected=read(run/'evaluation/test_results.json')['wrist_swap']
    wrist=scores['wrist']
    checks=[wrist['scored']==expected['n'],wrist['toward']==expected['toward_gt1'],wrist['away']==expected['away_gt1'],
            wrist['within1']==expected['within_1']]
    max_null=max(r['changes']['unchanged']['displacement_3d_mm'] for r in rows)
    assert scores['unchanged']['within1']==wrist['scored']
    by_direction={side:all_modes([r for r in rows if r['expected']==side]) for side in ('left','right')}
    by_recipient={str(idx):all_modes([r for r in rows if r['receiver']==idx]) for idx in sorted(ep_records)}
    by_time={str(t):all_modes([r for r in rows if r['frame']==t]) for t in eligible}
    by_group={g:all_modes([r for r in rows if r['receiver_group']==g]) for g in GROUPS}
    summary=dict(profile=KEY,checkpoint_sha256=runner.PROFILES[KEY]['sha256'],actual_station_entry='runner.load_policy',
                 times_from_trimmed_start=[0,8,16,24,32],stamps_eligible_reverse_ranks=eligible,
                 observations='8 consecutive frames, train-order overhead then wrist, receiver measured pose and 8-step anchor',
                 direction_truth='Last-frame wood center minus jaw center in wrist pixels. Score a donor-receiver difference of at least 5 px when both can be detected. Use the receiver wrist-left XY axis and endpoint change versus unchanged receiver.',
                 modes=scores,by_expected=by_direction,by_recipient=by_recipient,by_frame=by_time,by_receiver_group=by_group,
                 max_null_displacement_mm=max_null,
                 comparison_with_frozen_wrist_evaluator=dict(expected=[expected['toward_gt1'],expected['away_gt1'],expected['within_1']],matched=all(checks)),
                 scored_q_difference_deg_median=median([r['receiver_donor_joint_delta_deg'] for r in rows if r['expected']]),
                 scope='Offline open-loop sensitivity to real-image history exchanges. Concurrent arm, fingers, object, background, and lighting can differ. Repeated episodes and reciprocal comparisons are correlated.')
    save('episodes.json',[ep_records[k] for k in sorted(ep_records)])
    save('pairs.json',rows);save('summary.json',summary)
    print(json.dumps({'counts':{k:[v['toward'],v['away'],v['within1']] for k,v in scores.items()},'matches':all(checks)}),flush=True)

if __name__=='__main__':main()
