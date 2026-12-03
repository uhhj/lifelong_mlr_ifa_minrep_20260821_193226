"""Replay archived model-ready PNGs with the original B1 chunk keys and both EMA policies."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.open('rb')]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(state):
    h=hashlib.sha256()
    for key,t in sorted(state.items()):
        a=t.detach().cpu().numpy()
        h.update(str((key,str(a.dtype),a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def stats(values):
    return dict(zip(('min','p10','median','p90','max'),
                    np.round(np.percentile(values,[0,10,50,90,100]),6).tolist()))


def model_for(folder,name):
    sys.path.insert(0,str(folder/'code'))
    spec=importlib.util.spec_from_file_location('replay_'+name,folder/'spatial74_policy.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cp=folder/'run/epoch_50.pt'
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['epoch']==50 and saved['global_step']==25200
    model=m.build_spatial_policy(saved['stats'],saved['config'])
    model.load_state_dict(saved['ema'],strict=True)
    norm=tensor_digest(model.normalizer.state_dict())
    identity=dict(checkpoint=sha(cp),source=sha(folder/'spatial74_policy.py'),normalizer=norm,
                  manifest=saved['manifest_sha256'],action_steps=saved['config']['action_steps'])
    return model.cuda().eval(),identity


def observe(session,entries,last,pixel_cache):
    data=[]
    q=[]
    history=last['history']
    assert len(history)==8 and history[-1]==last['stamp'] and all(a<b for a,b in zip(history,history[1:]))
    for h in history:
        row=entries[h]
        if h not in pixel_cache:
            filepath=session/row['images']['model']
            assert filepath.suffix.lower()=='.png'
            bgr=cv2.imread(str(filepath),cv2.IMREAD_COLOR)
            assert bgr.shape==(128,256,3) and bgr.dtype==np.uint8
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            pixel_cache[h]=np.stack(np.split(rgb,2,axis=1))
        data.append(pixel_cache[h])
        q.append(row['q'])
    pairs=torch.from_numpy(np.stack(data)).cuda().permute(1,0,4,2,3).contiguous().float().div_(255)
    return {'overhead':pairs[0:1], 'wrist':pairs[1:2],
            'agent_pos':torch.tensor(q,dtype=torch.float32,device='cuda')[None]}


def pose_reader(work,old):
    geom=work/'offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py'
    assert sha(geom)==old['geometry_sha256']
    sys.path.insert(0,str(geom.parent))
    from fit_gripper import flange
    offset=np.asarray(old['flange_tip_mm'])
    def fk(q):
        T=flange(np.degrees(np.asarray(q,dtype=np.float64)[None,:6]))[0]
        return T[:3,3]+T[:3,:3]@offset,T[:3,:3]
    return fk


def twist(R,S):
    v=Rotation.from_matrix(S.T@R).as_quat()
    return (np.degrees(2*np.arctan2(v[2],v[3]))+180)%360-180


def describe(rows):
    return {k:stats([s[k] for s in rows]) for k in ('radial_mm','twist_deg','absolute_radial_mm','absolute_twist_deg')}


def compare(first,second):
    vals={}
    for k,unit in [('radial_mm','mm'),('twist_deg','deg')]:
        old=np.array([s[k] for s in first]);new=np.array([s[k] for s in second])
        gain=np.abs(old)-np.abs(new)
        vals[k]=dict(gain_in_abs_error=stats(gain),closer_count=int(sum(gain>0)),
                     improved_by_over_one=int(sum(gain>1)),worse_by_over_one=int(sum(gain< -1)),unit=unit)
    return vals


@torch.inference_mode()
def main(work,prior_rows,prior_matches,reports,private):
    old=read(reports/'piper_b1_pregrasp_pose_20261203/evidence.json')
    reference=read(prior_rows)
    matches=read(prior_matches)
    d=work/'offline_diagnostics'
    station=work/'piper_test_console_pika_b1_full_v1'
    profile=read(station/'profiles.json')['B1-pure-ode74-20261202']
    original=d/'b1_spatial74_20261202'
    reduced=d/'b1_reduced_proprio74_20261203'
    compare_manifest=read(reduced/'results.json')
    previous_id=read(original/'episode_outcomes.json')['identity']
    src=d/'b1_ode_lerobot_20261123/code/reference'
    sys.path.insert(0,str(src))
    baseline,bid=model_for(original,'baseline')
    candidate,cid=model_for(reduced,'candidate')
    assert bid['checkpoint']==compare_manifest['baseline_sha256']==profile['sha256']==previous_id['candidate_sha256']
    assert cid['checkpoint']==compare_manifest['candidate_sha256']
    assert bid['normalizer']==cid['normalizer'] and bid['manifest']==cid['manifest']==profile['manifest']
    ids={'deployed_and_training_control':bid,'reduced':cid,'earlier_distinct_historical_comparator':previous_id['original_sha256']}
    fk=pose_reader(work,old)
    table=np.asarray(read(station/'b1_coupled_calibration.json')['overhead_matrix'])
    experts=reference['expert']
    by_id={s['id']:np.array(s['R']) for s in experts}
    u=np.asarray(old['base_xy_radial_unit'])
    expert_radial=np.asarray([s['radial_mm'] for s in experts if s['uv'] is not None])
    observed_median=np.median(expert_radial)
    lo,hi=np.array([expert_radial.min(),expert_radial.max()])-observed_median
    all_private={}
    out={'identity':ids,'runs':{},'runtime':{'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(),
        'cudnn':torch.backends.cudnn.version(),'cuda':torch.version.cuda,'eps_mode':'deployment center of sampled component, seed 42 reset separately for each run and policy'},
        'reference_radial_centered_range_mm':[lo,hi]}
    for name,field in reference['field'].items():
        folder=next(p for p in (work/'policy_runs').glob('20261202_'+name+'*_B1-pure-ode74-*') if p.is_dir())
        incoming=lines(folder/'inputs.jsonl')
        mainlog=lines(folder.with_suffix('.jsonl'))
        pv=next(r for r in mainlog if r['event']=='preview')
        assert pv['policy']['sha256']==bid['checkpoint'] and pv['policy']['manifest']==bid['manifest']
        by={r['stamp']:r for r in incoming}
        ex=[r for r in incoming if r['mode_at_query']=='execute']
        assert len(by)==len(incoming) and len(set(r['plan']['execution'] for r in ex))==1
        assert all(r['plan']['ready'] for r in ex)
        chunk_rows=[r for r in ex if r['plan']['chunk_stamp']==r['stamp']]
        assert all(r['plan']['offset']==0 for r in chunk_rows)
        assert {r['stamp'] for r in chunk_rows}=={r['plan']['chunk_stamp'] for r in ex}
        exp_matches=matches[name]['matching']['before_joint_and_image']
        assert [s['seq'] for s in field]==[s['seq'] for s in exp_matches]
        block=np.r_[field[0]['uv'],1]@table
        origin=block@u+observed_median
        cache={}
        chunks={key:observe(folder,by,by[key],cache) for key in [r['stamp'] for r in chunk_rows]}
        def measure(q,f):
            tcp,R=fk(q)
            radial=float(tcp[:2]@u-origin)
            rotation=twist(R,by_id[f['nearest_orientation_expert_id']])
            return dict(radial_mm=radial,twist_deg=rotation,absolute_radial_mm=abs(radial),absolute_twist_deg=abs(rotation))

        metrics={}
        all_private[name]={}
        model_results={}
        baseline_errors=[]
        for label,model in [('deployed',baseline),('reduced',candidate)]:
            # B1Predictor seeds at the switch to execution. Every earlier plan consumes
            # one mixture draw, including plans preceding the selected 70 low wrist frames.
            torch.manual_seed(42)
            paths={}
            for r in chunk_rows:
                stamp=r['stamp']
                plan=r['plan']
                anchor=np.array(plan['anchor'],np.float32)
                assert np.array_equal(anchor,np.array(plan['previous_sent'],np.float32))
                a0=torch.from_numpy(anchor[None]).cuda()
                paths[stamp]=model.predict_action(chunks[stamp],a0=a0,eps_center=True)['action'][0].cpu().numpy()
                assert paths[stamp].shape==(8,7)
            if label=='deployed':
                for r in ex:
                    q=paths[r['plan']['chunk_stamp']][r['plan']['offset']]
                    baseline_errors.append(np.asarray(q)-r['p'])
            model_results[label]={}
            for view in ['past_sent_step','same_observation_step','fresh_eighth_zero_eps']:
                rows=[]
                for f,packet in zip(field,exp_matches):
                    ref=by[packet['source_stamp']]
                    assert ref['cameras']['wrist']['sequence']==f['seq']
                    if view=='fresh_eighth_zero_eps':
                        real=observe(folder,by,ref,cache)
                        a0=torch.tensor(ref['plan']['previous_sent'],dtype=torch.float32,device='cuda')[None]
                        q=model.predict_action(real,a0=a0,eps=torch.zeros_like(a0))['action'][0,7].cpu().numpy()
                    else:
                        p=by[packet['packet_stamp']] if view=='past_sent_step' else ref
                        if view=='past_sent_step':
                            assert p['plan']['chunk_stamp']==packet['chunk_stamp'] and p['plan']['offset']==packet['offset']
                        q=paths[p['plan']['chunk_stamp']][p['plan']['offset']]
                    rows.append(measure(q,f))
                model_results[label][view]=rows
        archived=[x['raw'] for x in exp_matches]
        baseline_rows=model_results['deployed']['past_sent_step']
        parity={k:stats(np.abs([s[k]-v[k] for s,v in zip(baseline_rows,archived)])) for k in ('radial_mm','twist_deg')}
        errors=np.abs(np.asarray(baseline_errors))
        parity['execute_all_count']=len(errors)
        parity['execute_all_seven_elements_exact_rows']=int(np.all(errors==0,axis=1).sum())
        parity['execute_all_max_abs_rad_per_joint']=errors[:,:6].max(axis=0).tolist()
        parity['execute_all_max_abs_deg_per_joint']=np.degrees(errors[:,:6].max(axis=0)).round(8).tolist()
        parity['execute_all_max_abs_gripper_mm']=float(errors[:,6].max())
        for view in ['past_sent_step','same_observation_step','fresh_eighth_zero_eps']:
            a,b=(model_results[k][view] for k in ('deployed','reduced'))
            metrics[view]={'deployed':describe(a),'reduced':describe(b),'reduced_vs_deployed':compare(a,b)}
            for label,items in [('deployed',a),('reduced',b)]:
                metrics[view][label]['within_expert_radial_range']=sum(bool(lo<=s['radial_mm']<=hi) for s in items)
        out['runs'][name]=dict(n=len(field),all_executed_observations=len(ex),distinct_chunk_plans=len(chunks),
            unique_measured_prior_steps=len({p['packet_stamp'] for p in exp_matches}),
            used_chunks_for_prior_steps=len({p['chunk_stamp'] for p in exp_matches}),old_log_parity=parity,metrics=metrics)
        all_private[name]=dict(sequences=[r['seq'] for r in field],models=model_results)
    if private:
        private.write_text(json.dumps(all_private,allow_nan=False))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('workspace','prior_private_rows','prior_private_matches','reports'):
        p.add_argument(arg,type=Path)
    p.add_argument('--private',type=Path)
    args=p.parse_args()
    result=main(args.workspace,args.prior_private_rows,args.prior_private_matches,args.reports,args.private)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
