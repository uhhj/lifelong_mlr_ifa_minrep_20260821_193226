"""Evaluate one-step GOAL on archived demonstration and ODE execution images."""
import argparse
from collections import Counter,defaultdict
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(v) for v in p.open('rb')]


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for s in iter(lambda:f.read(4*2**20),b''):
            h.update(s)
    return h.hexdigest()


def stats(x):
    return dict(zip(['min','p10','median','p90','max'],np.percentile(x,[0,10,50,90,100]).round(5).tolist()))


def load_source(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def files(folder,role):
    return sorted((folder/'episode0/camera/color'/role).glob('*.jpg'),key=lambda p:Decimal(p.stem))


def features(front,pixels):
    arr=torch.from_numpy(np.stack(pixels)).cuda().permute(0,3,1,2).float()/255
    # The archived B1 training recipe casts the frozen visual representation to FP16.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        v=front.vision(pixel_values=(arr-front.mean)/front.std).pooler_output
        tag=front.language[0]
        z=front.proj(v)*(1+front.scale(tag))+front.shift(tag)
    return z.reshape(-1,2,512).half().cpu()


def from_camera(bgr):
    assert bgr.shape==(480,640,3)
    rgb=cv2.cvtColor(cv2.resize(bgr,(224,168),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    return cv2.copyMakeBorder(rgb,28,28,0,0,cv2.BORDER_CONSTANT,value=(123,117,104))


def prediction(policy,v,q):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        _,out=policy(v.cuda()[None],torch.as_tensor(q,dtype=torch.float32,device='cuda')[None],
                     torch.tensor([0],device='cuda'))
    assert out.shape==(1,7) and torch.isfinite(out).all()
    return out[0].cpu().numpy()


def pair_scores(rows):
    result={}
    for view in ('overhead','both'):
        pairs=defaultdict(list)
        for r in rows:
            if r['view']==view:
                pairs[r['pair']].append(r)
        assert len(pairs)==16 and all(len(v)==2 for v in pairs.values())
        vals=np.array([np.mean([r['mm'] for r in v]) for v in pairs.values()])
        twists=np.array([np.mean([abs(r['twist_deg']) for r in v]) for v in pairs.values()])
        directions={}
        for k in ('near','far','left','right'):
            values=[r['mm'] for r in rows if r['view']==view and r['direction']==k]
            directions[k]=dict(directed_n=len(values),median_mm=float(np.median(values)))
        result[view]=dict(pairs=len(vals),median_mm=float(np.median(vals)),over_1mm=int(sum(vals>1)),
                          below_minus_1mm=int(sum(vals < -1)),negative=int(sum(vals<0)),by_direction=directions,
                          pair_mean_abs_local_axis_twist_change_deg=stats(twists))
    return result


def movements(q,r,fk,ref,origin,u):
    tip,rot=fk(q)
    delta=Rotation.from_matrix(ref.T@rot).as_quat()
    return dict(radial_mm=tip[:2]@u-origin,twist_deg=(np.degrees(2*np.arctan2(delta[2],delta[3]))+180)%360-180)


@torch.inference_mode()
def run(work,priorrows,priormatches,reports,private):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    d=work/'offline_diagnostics'
    folder=work/'offline_training/b123_goal_recapture_20261125_full'
    sys.path.insert(0,str(folder))
    import piper_base as base
    import refresh
    config=read(folder/'config.json')
    final=folder/'final.pt'
    ver=read(folder/'verification.json')
    assert sha(final)==ver['final_sha256']==read(folder/'finished.json')['checkpoint_sha256']
    assert sha(folder/'piper_base.py')==config['script_sha256'] and sha(folder/'refresh.py')==config['adapter_sha256']
    pre=read(folder/'manifest.json')
    assert sha(folder/'manifest.json')==config['manifest_sha256']
    frozen=torch.load(final,map_location='cpu',weights_only=True)
    assert frozen['config']==config and frozen['epoch']==12
    state,front,_=refresh.initialize(folder)
    policy=base.Policy(state,front.language.cpu(),config['normalization'])
    policy.load_state_dict(frozen['policy'],strict=True)
    policy.cuda().eval()
    del state,frozen
    arch=read(priorrows)
    previous=read(priormatches)
    fkmeta=read(reports/'piper_b1_pregrasp_pose_20261203/evidence.json')
    geom=d/'b1_spatial_ablation_20261121_2034/fit_gripper.py'
    assert sha(geom)==fkmeta['geometry_sha256']
    flange=load_source('offline_gripper_fk',geom).flange
    offset=np.array(fkmeta['flange_tip_mm'])
    def fk(q):
        T=flange(np.degrees(np.asarray(q,dtype=float)[None,:6]))[0]
        return T[:3,3]+T[:3,:3]@offset,T[:3,:3]
    def xy(q):
        return fk(q)[0][:2]
    def swap_motion(q0,q1,unit):
        xyz,rot=fk(q0)
        xyz1,rot1=fk(q1)
        delta=Rotation.from_matrix(rot.T@rot1).as_quat()
        return dict(mm=(xyz1[:2]-xyz[:2])@unit,
                    twist_deg=(np.degrees(2*np.arctan2(delta[2],delta[3]))+180)%360-180)
    b1={r['id'] for r in pre['episodes'] if r['task']==0}
    ode74=set(read(d/'b1_spatial74_20261202/coverage.json')['episodes'])
    pairtable=read(d/'b1_vision_contrasts_20261124/final.json')['geometry']
    pairs=pairtable['pairs']
    pairids={x for p in pairs for x in p}
    assert len(b1)==50 and len(ode74)==74 and len(pairs)==16 and len(pairids)==32
    # Source-level check for one archived independently verified raw GOAL training sample.
    verified=ver['raw_training_windows'][0]
    m=next(r for r in pre['episodes'] if r['id']==verified['episode'])
    ep=refresh.episode_data(work,m)
    at=verified['row']
    train_v=front.encode(ep['cameras'],list(range(at-7,at+1)),0)
    delta=prediction(policy,train_v,ep['q'][at-7:at+1])-ep['a'][at]
    audit=dict(joint_mae_deg=float(np.mean(np.abs(np.degrees(delta[:6])))),grip_abs_mm=float(abs(delta[6])))
    assert abs(audit['joint_mae_deg']-verified['joint_mae_deg'])<.01 and abs(audit['grip_abs_mm']-verified['gripper_mae_mm'])<.07
    ode_input=torch.load(d/'b1_reduced_proprio74_20261203/private_placement_inputs.pt',map_location='cpu',weights_only=True)
    assert [list(t) for t in ode_input['pairs']]==pairs
    points=read(d/'b1_vision_contrasts_20261124/points.json')
    for k,v in read(d/'b1_vision_contrasts_20261124/annotations.json').items():
        points[int(k)].update(v)
    ranked={r['id']:r for r in read(d/'b1_ode_lerobot_20261123/selection.json')['ranking']}
    selected={r['episode']:r for r in points if r['episode'] in pairids}
    cases={}
    for name,p in selected.items():
        meta=ranked[name]
        folder_e=work/'batches/B1_20261123'/meta['source']
        assert sha(folder_e/'alignment.jsonl')==meta['alignment_sha256']
        data=lines(folder_e/'alignment.jsonl')
        t=meta['first']+p['close']-18
        ids=list(range(t-7,t+8))
        cams=[files(folder_e,cam) for cam in ('overhead','wrist')]
        for idx in ids:
            assert all(abs(int(Decimal(c[idx].stem)*10**9)-data[idx]['sample_monotonic_ns'])<=500 for c in cams)
        v=torch.cat([front.encode(cams,ids[i:i+4],0) for i in range(0,len(ids),4)])
        q=np.asarray([data[i]['feedback']['joints_rad']+[data[i]['feedback']['gripper_mm']] for i in ids],np.float32)
        ode=ode_input['cases'][name]
        assert np.array_equal(q[:8],ode['obs']['agent_pos'].numpy()[0])
        new_obs={}
        for role,paths in zip(('overhead','wrist'),cams):
            all_pixels=[]
            for idx in ids:
                src=cv2.imread(str(paths[idx]))
                view=cv2.copyMakeBorder(src,80,80,0,0,cv2.BORDER_CONSTANT,value=0)
                px=cv2.cvtColor(cv2.resize(view,(128,128),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                all_pixels.append(px)
            tensor=torch.from_numpy(np.stack(all_pixels)).permute(0,3,1,2).contiguous().cuda().float().div_(255).cpu()
            assert torch.equal(tensor[:8],ode['obs'][role][0]),(name,role,(tensor[:8]-ode['obs'][role][0]).abs().max().item())
            new_obs[role]=tensor[7:15][None]
        new_obs['agent_pos']=torch.from_numpy(q[7:15])[None]
        new_previous=torch.tensor(data[t+6]['target']['joints_rad']+[data[t+6]['target']['gripper_mm']],dtype=torch.float32)[None]
        goal=np.r_[p['uv'],1]@np.asarray(pairtable['table_map'])
        assert np.allclose(goal,ode['goal'].numpy(),atol=1e-4)
        stamps=[data[i]['sample_monotonic_ns'] for i in ids]
        cases[name]=dict(q=q,v=v,goal=goal,gap7_ms=(stamps[-1]-stamps[7])/1e6,
                         later_obs=new_obs,later_previous=new_previous)
    labels={(r['recipient'],r['donor']):r['direction'] for r in read(d/'b1_reduced_proprio74_20261203/outcomes.json')}
    pairrows=defaultdict(list)
    for i,(l,r) in enumerate(pairs):
        for a,b in ((l,r),(r,l)):
            src,dst=cases[a],cases[b]
            unit=dst['goal']-src['goal']
            unit=unit/np.linalg.norm(unit)
            for label,j in [('goal_native_one',0),('goal_eighth_observed',7)]:
                # Eight calls cannot be rolled open-loop; j=7 uses recorded future states/images.
                va=src['v'][j:j+8]
                qb=src['q'][j:j+8]
                own=prediction(policy,va,qb)
                for view in ('overhead','both'):
                    swapped=dst['v'][j:j+8].clone()
                    if view=='overhead':
                        swapped[:,1]=va[:,1]
                    pose_delta=swap_motion(own,prediction(policy,swapped,qb),unit)
                    pairrows[label].append(dict(pair=i,view=view,**pose_delta,direction=labels[(a,b)]))
    # Compare exactly the ODE first step at t (equal horizon) and its eighth at t (open loop).
    sys.path.insert(0,str(d/'b1_ode_lerobot_20261123/code/reference'))
    lib=load_source('frozen_ode',d/'b1_reduced_proprio74_20261203/placement_replay.py')
    for name,variant in [('ode_deployed','b1_spatial74_20261202'),('ode_reduced','b1_reduced_proprio74_20261203')]:
        model,_,cp_sha=lib.policy(d/variant,name)
        for i,(l,r) in enumerate(pairs):
            for a,b in ((l,r),(r,l)):
                s=ode_input['cases'][a]; donor=ode_input['cases'][b]
                obs={k:v.cuda() for k,v in s['obs'].items()}
                init=s['previous'].cuda()
                def path(o):
                    return model.predict_action(o,a0=init,eps=torch.zeros_like(init))['action'][0].cpu().numpy()
                q=path(obs)
                unit=cases[b]['goal']-cases[a]['goal'];unit=unit/np.linalg.norm(unit)
                for view in ('overhead','both'):
                    swap={**obs,'overhead':donor['obs']['overhead'].cuda()}
                    if view=='both':
                        swap['wrist']=donor['obs']['wrist'].cuda()
                    q2=path(swap)
                    for j in (0,7):
                        pairrows[name+'_step'+str(j+1)].append(dict(pair=i,view=view,
                            **swap_motion(q[j],q2[j],unit),direction=labels[(a,b)]))
                if name=='ode_reduced':
                    late={k:v.cuda() for k,v in cases[a]['later_obs'].items()}
                    # Native first step at observation t+7; excludes all future samples after t+7.
                    a0=cases[a]['later_previous'].cuda()
                    def late_target(o):
                        return model.predict_action(o,a0=a0,eps=torch.zeros_like(a0))['action'][0,0].cpu().numpy()
                    own=late_target(late)
                    for view in ('overhead','both'):
                        swap={**late,'overhead':cases[b]['later_obs']['overhead'].cuda()}
                        if view=='both':swap['wrist']=cases[b]['later_obs']['wrist'].cuda()
                        pairrows['ode_reduced_eighth_observed'].append(dict(pair=i,view=view,
                            **swap_motion(own,late_target(swap),unit),direction=labels[(a,b)]))
        if name=='ode_reduced':
            reduced_model=model
        del model
    ref_by_id={r['id']:np.asarray(r['R']) for r in arch['expert']}
    u=np.array(fkmeta['base_xy_radial_unit'])
    med=np.median([r['radial_mm'] for r in arch['expert'] if r['uv'] is not None])
    table=np.array(read(work/'piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json')['overhead_matrix'])
    field={}
    priormeta=read(reports/'piper_b1_pregrasp_before_opening_20261203/evidence.json')
    fieldprivate={}
    for name,poses in arch['field'].items():
        session=next(r for r in priormeta['field'] if r['run']==name)
        p=work/'policy_runs'/session['session']
        incoming=lines(p/'inputs.jsonl')
        by={r['stamp']:r for r in incoming}
        execute=[r for r in incoming if r['mode_at_query']=='execute']
        clean=[r for r in execute if max(max(c['host_monotonic_ns'] for c in r['cameras'].values()),max(r['feedback_ns'].values()))<session['marker_ns']]
        idx={r['stamp']:i for i,r in enumerate(clean)}
        paired=previous[name]['matching']['before_joint_and_image']
        assert [r['seq'] for r in poses]==[r['seq'] for r in paired]
        origin=(np.r_[poses[0]['uv'],1]@table)@u+med
        todo=set()
        for rec in paired:
            i=idx[rec['source_stamp']]
            todo.update([rec['source_stamp'],rec['packet_stamp']])
            if i+7<len(clean):todo.add(clean[i+7]['stamp'])
        needed=sorted({h for stamp in todo for h in by[stamp]['history']})
        feat={};pixelerr=[]
        for i in range(0,len(needed),4):
            pixels=[]
            subset=needed[i:i+4]
            for stamp in subset:
                r=by[stamp]
                combined=cv2.imread(str(p/r['images']['scene']))
                original=cv2.imread(str(p/r['images']['model']))
                assert combined.shape==(480,1280,3) and original.shape==(128,256,3)
                pixels.extend([from_camera(b) for b in np.split(combined,2,axis=1)])
                reduced=[cv2.resize(cv2.copyMakeBorder(b,80,80,0,0,cv2.BORDER_CONSTANT,value=0),(128,128),interpolation=cv2.INTER_AREA) for b in np.split(combined,2,axis=1)]
                err=np.abs(np.hstack(reduced).astype(np.int16)-original.astype(np.int16))
                pixelerr.append(float(err.mean()))
            feat.update(zip(subset,features(front,pixels)))
        made={}; reduced_targets={}
        for stamp in todo:
            hs=by[stamp]['history']
            assert len(hs)==8 and hs[-1]==stamp
            q=[by[h]['q'] for h in hs]
            made[stamp]=prediction(policy,torch.stack([feat[h] for h in hs]),q)
            # At each time request a new chunk on the genuine model-ready ODE PNG history.
            # Its first position is a same-time unit for the GOAL single vector.
            ys=[cv2.cvtColor(cv2.imread(str(p/by[h]['images']['model'])),cv2.COLOR_BGR2RGB) for h in hs]
            assert all(y.shape==(128,256,3) for y in ys)
            stacked=torch.from_numpy(np.stack(ys)).cuda().permute(0,3,1,2).float()/255
            obs=dict(overhead=stacked[:,:,:,:128].contiguous()[None],wrist=stacked[:,:,:,128:].contiguous()[None],
                     agent_pos=torch.tensor(q,dtype=torch.float32,device='cuda')[None])
            a0=obs['agent_pos'][:,-1]
            reduced_targets[stamp]=reduced_model.predict_action(obs,a0=a0,eps=torch.zeros_like(a0))['action'][0,0].cpu().numpy()
        values=defaultdict(list);dt=[]
        for f,rec in zip(poses,paired):
            S=ref_by_id[f['nearest_orientation_expert_id']]
            def evaluate(key,stamp):
                values[key].append(movements(made[stamp],f,fk,S,origin,u))
                values['reduced_step1_'+key].append(movements(reduced_targets[stamp],f,fk,S,origin,u))
            evaluate('native_one_on_prior_packet_input',rec['packet_stamp'])
            evaluate('native_one_on_current_image',rec['source_stamp'])
            i=idx[rec['source_stamp']]
            if i+7<len(clean):
                evaluate('eighth_observed_before_marker',clean[i+7]['stamp'])
                dt.append((clean[i+7]['stamp']-clean[i]['stamp'])/1e6)
        field[name]={k:dict(n=len(v),radial_mm=stats([s['radial_mm'] for s in v]),
                             twist_deg=stats([s['twist_deg'] for s in v])) for k,v in values.items()}
        field[name]['teacher_forced_t_to_t7_ms']=stats(dt)
        field[name]['scene_compression_check_128px_mean_abs_rgb_levels']=stats(pixelerr)
        fieldprivate[name]=values
    if private:
        private.write_text(json.dumps(dict(placement=pairrows,field=fieldprivate),allow_nan=False))
    return dict(goal_final=sha(final),pretraining=base.GOAL_SHA,training_source=sha(folder/'piper_base.py'),
                normalization_training_count=len(pre['episodes']),training_by_task=dict(Counter(r['task'] for r in pre['episodes'])),
                validation_count=config['validation_episodes'],training_fits=ver['training_metrics'],
                base50_overlap_ode74=len(ode74&b1),base50_overlap_32=len(pairids&b1),
                matched_expert23_overlap_goal50=len(b1&set(ref_by_id)),matched_expert23_overlap_ode74=len(ode74&set(ref_by_id)),
                train_raw_sample_check=audit,language=config['language'][0],demo_t_to_t7_ms=stats([r['gap7_ms'] for r in cases.values()]),
                placement={k:pair_scores(v) for k,v in pairrows.items()},field=field)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    for k in ('work','prior_rows','prior_matches','reports'):args.add_argument(k,type=Path)
    args.add_argument('--private',type=Path)
    a=args.parse_args()
    print(json.dumps(run(a.work,a.prior_rows,a.prior_matches,a.reports,a.private),indent=2,sort_keys=True,allow_nan=False))
