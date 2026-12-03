"""Same-horizon supplement for a frozen native-ROI ODE. Files only."""
import argparse
from decimal import Decimal
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from goal_replay import files, lines, load_source, movements, pair_scores, read, sha, stats


def wrist_chw(bgr):
    assert bgr.shape == (480,640,3)
    square=cv2.copyMakeBorder(bgr,80,80,0,0,cv2.BORDER_CONSTANT,value=0)
    tiny=cv2.resize(square,(128,128),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(tiny,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()


def cached_pixels(t):
    return t.mul(255).round().byte().cpu().numpy()


def data(work,prior,packets,reports):
    diag=work/'offline_diagnostics'
    new=diag/'b1_native_roi_imagenet74_20261203'
    view=load_source('frozen_native_view',new/'native_view.py')
    assert view.ROI==(0,80,576,464) and view.SIZE==(288,192) and view.CROP==(272,176)
    assert len(read(new/'coverage.json')['episodes']) == 74
    reduced=diag/'b1_reduced_proprio74_20261203'
    old=torch.load(reduced/'private_placement_inputs.pt',map_location='cpu',weights_only=True)
    geometry=read(diag/'b1_vision_contrasts_20261124/final.json')['geometry']
    assert geometry['pairs']==[list(p) for p in old['pairs']]
    labels={(r['recipient'],r['donor']):r['direction'] for r in read(reduced/'outcomes.json')}
    setup=diag/'b1_vision_contrasts_20261124'
    points=read(setup/'points.json')
    for k,v in read(setup/'annotations.json').items():
        points[int(k)].update(v)
    rank={r['id']:r for r in read(diag/'b1_ode_lerobot_20261123/selection.json')['ranking']}
    batches={}
    for point in points:
        ep=point['episode']
        if ep not in old['cases']:
            continue
        row=rank[ep]
        folder=work/'batches/B1_20261123'/row['source']
        assert sha(folder/'alignment.jsonl')==row['alignment_sha256']
        records=lines(folder/'alignment.jsonl')
        t=row['first']+point['close']-18
        idx=range(t-7,t+8)
        images={k:files(folder,k) for k in ('overhead','wrist')}
        head=[]; wrist=[]; q=[]
        for i in idx:
            assert all(abs(int(Decimal(paths[i].stem)*10**9)-records[i]['sample_monotonic_ns'])<=500 for paths in images.values())
            top=cv2.imread(str(images['overhead'][i]))
            hand=cv2.imread(str(images['wrist'][i]))
            head.append(view.overhead_chw(top))
            wrist.append(wrist_chw(hand))
            fb=records[i]['feedback']
            q.append(fb['joints_rad']+[fb['gripper_mm']])
            if i<=t:
                assert np.array_equal(wrist_chw(top),cached_pixels(old['cases'][ep]['obs']['overhead'][0,i-(t-7)]))
        assert np.array_equal(np.stack(wrist[:8]),cached_pixels(old['cases'][ep]['obs']['wrist'][0]))
        q=np.array(q,np.float32)
        assert np.array_equal(q[:8],old['cases'][ep]['obs']['agent_pos'][0].numpy())
        goal=np.r_[point['uv'],1]@np.array(geometry['table_map'])
        assert np.allclose(goal,old['cases'][ep]['goal'].numpy(),atol=1e-4)
        batches[ep]=dict(overhead=np.stack(head),wrist=np.stack(wrist),q=q,goal=goal)
    assert len(batches)==32 and set(batches)==set(old['cases'])
    previous=read(prior)
    prior_matches=read(packets)
    prior_stats=read(reports/'piper_b1_pregrasp_pose_20261203/evidence.json')
    field_meta=read(reports/'piper_b1_pregrasp_before_opening_20261203/evidence.json')
    topmap=np.array(read(work/'piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json')['overhead_matrix'])
    u=np.array(prior_stats['base_xy_radial_unit'])
    refs={r['id']:np.array(r['R']) for r in previous['expert']}
    med=np.median([r['radial_mm'] for r in previous['expert'] if r['uv'] is not None])
    field={}
    for name,rows in previous['field'].items():
        meta=next(r for r in field_meta['field'] if r['run']==name)
        sess=work/'policy_runs'/meta['session']
        incoming=lines(sess/'inputs.jsonl')
        entries={r['stamp']:r for r in incoming}
        matches=prior_matches[name]['matching']['before_joint_and_image']
        assert [r['seq'] for r in rows]==[r['seq'] for r in matches]
        clean=[r for r in incoming if r['mode_at_query']=='execute' and
               max(max(c['host_monotonic_ns'] for c in r['cameras'].values()),max(r['feedback_ns'].values()))<meta['marker_ns']]
        index={r['stamp']:i for i,r in enumerate(clean)}
        origin=(np.r_[rows[0]['uv'],1]@topmap)@u+med
        raw={}
        cases=[]
        for row,matched in zip(rows,matches):
            now=matched['source_stamp']
            assert entries[now]['cameras']['wrist']['sequence']==row['seq']
            i=index[now]
            when={'current':now,'prior_packet':matched['packet_stamp']}
            if i+7<len(clean):when['eighth_observed']=clean[i+7]['stamp']
            for stamp in when.values():
                hist=entries[stamp]['history']
                assert len(hist)==8 and hist[-1]==stamp
                for key in hist:
                    if key in raw:continue
                    item=entries[key]
                    frame=cv2.imread(str(sess/item['images']['scene']))
                    saved=cv2.imread(str(sess/item['images']['model']))
                    assert frame.shape==(480,1280,3) and saved.shape==(128,256,3)
                    hand=cv2.cvtColor(saved[:,128:],cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()
                    raw[key]=(view.overhead_chw(frame[:,:640]),hand,np.asarray(item['q'],np.float32))
            cases.append(dict(keys={k:entries[s]['history'] for k,s in when.items()},ref=refs[row['nearest_orientation_expert_id']]))
        field[name]=dict(cases=cases,raw=raw,origin=origin)
    return geometry['pairs'],labels,batches,previous,prior_stats,u,field


def to_gpu(chw):
    return torch.from_numpy(np.ascontiguousarray(chw)).cuda().float().div_(255)[None]


@torch.inference_mode()
def evaluate(work,prior,matches,reports,dry):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pairs,labels,batches,previous,metadata,u,field=data(work,prior,matches,reports)
    if dry:
        return dict(pairs=len(pairs),placement_episodes=len(batches),field_frames=[len(s['cases']) for s in field.values()])
    diag=work/'offline_diagnostics'
    new=diag/'b1_native_roi_imagenet74_20261203'
    sys.path[:0]=[str(new),str(diag/'b1_ode_lerobot_20261123/code/reference')]
    lib=load_source('frozen_replay',diag/'b1_reduced_proprio74_20261203/placement_replay.py')
    model,_,checkpoint=lib.policy(new,'native_first_step')
    geom=diag/'b1_spatial_ablation_20261121_2034/fit_gripper.py'
    assert sha(geom)==metadata['geometry_sha256'] and len(previous['expert'])==23
    flange=load_source('fk_pose',geom).flange
    offset=np.array(metadata['flange_tip_mm'])
    def fk(q):
        T=flange(np.degrees(np.asarray(q,dtype=float)[None,:6]))[0]
        return T[:3,3]+T[:3,:3]@offset,T[:3,:3]
    def predict(head,hand,q):
        state=torch.tensor(q,dtype=torch.float32,device='cuda')[None]
        obs=dict(overhead=to_gpu(head),wrist=to_gpu(hand),agent_pos=state)
        a0=state[:,-1]
        return model.predict_action(obs,a0=a0,eps=torch.zeros_like(a0))['action'][0,0].cpu().numpy()
    scores={}
    for label,j in [('native_first',0),('native_eighth_observed',7)]:
        rows=[]; window=slice(j,j+8)
        for idx,(l,r) in enumerate(pairs):
            for a,b in ((l,r),(r,l)):
                src,dst=batches[a],batches[b]
                unit=dst['goal']-src['goal']
                unit/=np.linalg.norm(unit)
                hand=src['wrist'][window]
                q=src['q'][window]
                tip,rot=fk(predict(src['overhead'][window],hand,q))
                for view in ('overhead','both'):
                    hand2=hand if view=='overhead' else dst['wrist'][window]
                    tip2,rot2=fk(predict(dst['overhead'][window],hand2,q))
                    rel=Rotation.from_matrix(rot.T@rot2).as_quat()
                    rows.append(dict(pair=idx,view=view,mm=(tip2[:2]-tip[:2])@unit,
                         twist_deg=(np.degrees(2*np.arctan2(rel[2],rel[3]))+180)%360-180,direction=labels[(a,b)]))
        scores[label]=pair_scores(rows)
    fieldout={}
    for name,context in field.items():
        got={}; values={}
        for item in context['cases']:
            for measure,keys in item['keys'].items():
                if keys[-1] not in got:
                    head,hand,states=zip(*(context['raw'][k] for k in keys))
                    got[keys[-1]]=predict(np.stack(head),np.stack(hand),np.stack(states))
                val=movements(got[keys[-1]],None,fk,item['ref'],context['origin'],u)
                values.setdefault(measure,[]).append(val)
        fieldout[name]={key:dict(n=len(rows),radial_mm=stats([s['radial_mm'] for s in rows]),
                          twist_deg=stats([s['twist_deg'] for s in rows])) for key,rows in values.items()}
    return dict(checkpoint_sha256=checkpoint,native_preprocessing=sha(new/'native_view.py'),
                task_model_sha256=sha(new/'spatial74_policy.py'),placement=scores,field=fieldout)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','prior','matches','reports'):p.add_argument(k,type=Path)
    p.add_argument('--verify-inputs',action='store_true')
    a=p.parse_args()
    print(json.dumps(evaluate(a.work,a.prior,a.matches,a.reports,a.verify_inputs),indent=2,sort_keys=True,allow_nan=False))
