"""Offline pose comparison for exactly the reviewed B1 wrist frames. No hardware imports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

OLD = Path(__file__).resolve().parent.parent / "piper_b1_pregrasp_before_opening_20261203"
sys.path.insert(0, str(OLD))
from review import pad_edge
from audit import get_camera_time

def read(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(line) for line in path.open("rb")]

def summary(x):
    return dict(zip(("min","p10","median","p90","max"), np.round(np.percentile(x,[0,10,50,90,100]),3).tolist()))

def pose(q,flange,offset):
    t=flange(np.rad2deg(np.asarray(q,dtype=float)[..., :6]))
    return t[...,:3,3]+t[...,:3,:3]@offset,t[...,:3,:3]

def metrics(x,R,anchor):
    radial=np.asarray(anchor)/np.linalg.norm(anchor)
    lateral=np.array([-radial[1],radial[0]])
    dist=x[:2]-anchor
    approach=R[:,2]
    return dict(radial_mm=dist@radial,lateral_mm=dist@lateral,z_mm=x[2],
                radial_tilt_deg=np.rad2deg(np.arctan2(approach[:2]@radial,-approach[2])),
                lateral_tilt_deg=np.rad2deg(np.arctan2(approach[:2]@lateral,-approach[2])),
                tilt_from_down_deg=np.rad2deg(np.arccos(np.clip(-approach[2],-1,1))))

def orientation_distance(R,S):
    return np.rad2deg((Rotation.from_matrix(R).inv()*Rotation.from_matrix(S)).magnitude())

def timestamp_match(q,times,wrist):
    # Field input carries first/last joint CAN timestamps, not the J3/J4 timestamp.
    # Caller supplies one representative time per axis, expert data supply times per axis pair.
    result=[]
    brackets=[]
    nearby=[]
    for axis in range(6):
        ts,indices=np.unique(times[:,axis],return_index=True)
        k=np.searchsorted(ts,wrist)
        if k==0 or k==len(ts):return None
        a,b=k-1,k
        brackets.append((ts[b]-ts[a])/1e6)
        nearby.append(min(wrist-ts[a],ts[b]-wrist)/1e6)
        f=(wrist-ts[a])/(ts[b]-ts[a])
        result.append(q[indices[a],axis]*(1-f)+q[indices[b],axis]*f)
    return np.array(result),max(brackets),max(nearby)

def vec_summary(x):
    x=np.asarray(x)
    return [summary(x[:,i]) for i in range(x.shape[1])]

def digest(values):
    return hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()

def inspect(work,private_path):
    cv2.setNumThreads(1)
    prior=read(OLD/"evidence.json")
    station=work/"piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from b1_height_vision import fingertip
    fkpath=work/"offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py"
    sys.path.insert(0,str(fkpath.parent))
    from fit_gripper import flange
    pr=read(station/"profiles.json")["B1-pure-ode74-20261202"]
    cfg=pr["safety_envelope"]
    assert hashlib.sha256(fkpath.read_bytes()).hexdigest()==cfg["geometry_sha256"]
    offset=np.array(cfg["flange_tip_mm"])
    table=np.array(read(station/"b1_coupled_calibration.json")["overhead_matrix"])
    db=work/pr["dataset"]
    meta=read(db/"metadata.json")
    assert meta['manifest_sha256']==pr['manifest'] and len(meta['episodes'])==74
    cache=np.load(db/"state.npy",mmap_mode="r")
    stamps=np.load(db/"stamps_ns.npy",mmap_mode="r")
    targets=np.load(db/"command.npy",mmap_mode="r")
    old_exp={r['id']:r for r in prior['episodes'] if r.get('edge_right_tip_px') is not None}
    assert len(old_exp)==23
    E=[]
    for ep in meta['episodes']:
        if ep['id'] not in old_exp:continue
        a,b=ep['start'],ep['stop']
        widths=targets[a:b,6]
        k=int(np.flatnonzero((widths[:-1]>55)&(widths[1:]<=55))[0])+1
        e=old_exp[ep['id']]
        alignment=lines(work/'recordings'/ep['id']/'alignment.jsonl')
        ts=stamps[a+k]
        matching=[i for i,r in enumerate(alignment) if r['sample_monotonic_ns']==ts]
        assert len(matching)==1
        r=alignment[matching[0]]
        q=np.array(r['feedback']['joints_rad']); assert np.allclose(q,cache[a+k,:6],rtol=0,atol=2e-6)
        t=r['cameras']['wrist']['monotonic_ns']
        tt=np.array([np.repeat(row['feedback']['component_monotonic_ns'][:3],2) for row in alignment])
        qs=np.array([row['feedback']['joints_rad'] for row in alignment])
        interp=timestamp_match(qs,tt,t)
        tip,rot=pose(q,flange,offset);assert abs(tip[2]-e['z'])<.006
        if interp is None: raise ValueError('expert frame unbracketed')
        ip,ir=pose(interp[0],flange,offset)
        E.append(dict(id=ep['id'],i=k,p=tip,R=rot,q=q,w=t,edge=e['edge_right_tip_px'],
                      uv=e['uv'],skew=max(abs(tt[matching[0]]-t))/1e6,span=np.ptp(tt[matching[0]])/1e6,
                      ip=ip,ir=ir,bracket=interp[1],near=interp[2]))
    F={}
    wall_offsets={}
    for run in ('215921','224036'):
        e=next(r for r in prior['field'] if r['run']==run)
        path=work/'policy_runs'/e['session']
        start=lines(path.with_suffix('.jsonl'))[0]
        wall_offsets[run]=start['wall_ns']-start['mono_ns']
        data=[r for r in lines(path/'inputs.jsonl') if r['mode_at_query']=='execute'
              and max(get_camera_time(r),max(r['feedback_ns'].values()))<e['marker_ns']]
        assert len(data)==e['premarker_images']
        qs=np.array([r['q'][:6] for r in data])
        tt=np.array([np.repeat((n['joint_first_ns']+(n['joint_last_ns']-n['joint_first_ns'])//2),6)
                     for n in [r['feedback_ns'] for r in data]])
        p,R=pose(qs,flange,offset)
        records=[]
        for i in np.flatnonzero((p[:,2]>=-12.7895)&(p[:,2]<=18.5805)):
            r=data[i]; cam=r['cameras']['wrist'];t=cam['host_monotonic_ns'];times=r['feedback_ns']
            img=cv2.imread(str(path/r['images']['scene']))
            edge=pad_edge(img[:,640:],fingertip)
            if edge is None:continue
            interp=timestamp_match(qs,tt,t)
            ip,ir=pose(interp[0],flange,offset) if interp is not None else (None,None)
            records.append(dict(id=int(i),seq=cam['sequence'],w=t,q=qs[i],p=p[i],R=R[i],edge=edge,uv=e['anchor_uv'],
                                skew=max(abs(times[k]-t) for k in ('joint_first_ns','joint_last_ns'))/1e6,
                                span=(times['joint_last_ns']-times['joint_first_ns'])/1e6,
                                ip=ip,ir=ir,bracket=interp[1] if interp else None,near=interp[2] if interp else None))
        assert len(records)==e['low_sequence_wrist']['resolved']
        assert abs(np.median([r['edge'] for r in records])-e['low_sequence_wrist']['edge_minus_right_tip_px']['median'])<=.011
        F[run]=records
    def anch(row):
        return np.r_[row['uv'],1.]@table
    anchored=[r for r in E if r['uv'] is not None]
    # Fix one common radial/lateral basis for the full reference and all pose comparisons.
    # Recompute only object-relative positions against the per-episode block.
    centre=np.mean([anch(F[r][0]) for r in F],axis=0)
    u=centre/np.linalg.norm(centre);v=np.array([-u[1],u[0]])
    def heading(r):
        flange_x=r['R'][:2,0]
        return np.arctan2(flange_x@v,flange_x@u)
    headings=np.array([heading(r) for r in E])
    heading_center=np.arctan2(np.sin(headings).mean(),np.cos(headings).mean())
    def basis(r):
        m=metrics(r['p'],r['R'],centre)
        angle=heading(r)-heading_center
        m['flange_x_heading_deg']=np.degrees(np.arctan2(np.sin(angle),np.cos(angle)))
        if r['uv'] is not None:
            m['radial_mm']=(r['p'][:2]-anch(r))@u
            m['lateral_mm']=(r['p'][:2]-anch(r))@v
        else:
            del m['radial_mm'],m['lateral_mm']
        return m
    def pose_summary(items):
        mm=[basis(r) for r in items]
        return {k:summary([a[k] for a in mm if k in a]) for k in sorted(set.union(*(set(a) for a in mm)))}
    def timing(items):
        inter=[r for r in items if r['ip'] is not None]
        return dict(n=len(items),n_bracketed=len(inter),stored_to_wrist_skew_ms=summary([r['skew'] for r in items]),
                    joint_group_span_ms=summary([r['span'] for r in items]),bracket_ms=summary([r['bracket'] for r in inter]),
                    closest_group_ms=summary([r['near'] for r in inter]),interpolation_xyz_change_mm=summary([np.linalg.norm(r['p']-r['ip']) for r in inter]),
                    interpolation_angle_change_deg=summary([orientation_distance(r['R'],r['ir']) for r in inter]))
    def complete(r):
        return dict(**r,**basis(r))
    def rotation_parts(r,s):
        relative=Rotation.from_matrix(s['R'].T@r['R'])
        q=relative.as_quat()
        twist=(np.degrees(2*np.arctan2(q[2],q[3]))+180)%360-180
        swing=np.degrees(np.arccos(np.clip(r['R'][:,2]@s['R'][:,2],-1,1)))
        return np.array([np.degrees(relative.magnitude()),swing,twist])
    def radial_components(items,ref):
        def decompose(r):
            tool=(r['R']@offset)[:2]@u
            tcp=(r['p'][:2]-anch(r))@u
            return np.array([tcp-tool,tool,tcp])
        diff=np.mean([decompose(r) for r in items],axis=0)-np.mean([decompose(r) for r in ref],axis=0)
        assert np.isclose(diff[0]+diff[1],diff[2])
        return dict(zip(('flange_center_minus_block_mm','rotated_flange_tip_offset_mm','tcp_minus_block_mm'),np.round(diff,3).tolist()))
    if private_path:
        def serial(obj):
            if isinstance(obj,np.ndarray):return obj.tolist()
            if isinstance(obj,np.generic):return obj.item()
            raise TypeError(type(obj))
        def with_reference(r):
            ordered=sorted(anchored,key=lambda s:np.linalg.norm(np.asarray(r['uv'])-s['uv']))
            closest=min(E,key=lambda s:orientation_distance(r['R'],s['R']))
            m=complete(r)
            m.update(nearest3_placement_expert_ids=[s['id'] for s in ordered[:3]],
                     nearest_orientation_expert_id=closest['id'],elapsed_rotation_components_deg=rotation_parts(r,closest))
            return m
        private_path.write_text(json.dumps(dict(expert=[complete(r) for r in E],
            field={k:[with_reference(r) for r in rows] for k,rows in F.items()}),default=serial))
    exp=pose_summary(E)
    # No circular seam is crossed for these archived poses.
    assert np.ptp([basis(r)['flange_x_heading_deg'] for group in [E,*F.values()] for r in group])<180
    hull=ConvexHull(np.array([r['uv'] for r in anchored]))
    err={}
    for axis in ('radial_mm','lateral_mm'):
        a=np.array([basis(r)[axis] for r in anchored])
        err[axis]=summary([abs(x-np.median(np.delete(a,i))) for i,x in enumerate(a)])
    out=dict(field={},expert_n=len(E),anchored_expert_n=len(anchored),expert_frame_key_sha256=digest([(r['id'],r['i'],r['w']) for r in E]),
             base_xy_radial_unit=np.round(u,6).tolist(),base_xy_lateral_unit=np.round(v,6).tolist(),
             heading_center_deg=round(float(np.degrees(heading_center)),3),
             flange_tip_mm=offset.tolist(),geometry_sha256=cfg['geometry_sha256'],expert=exp,expert_timing=timing(E),
             centered_anchored_expert_loo_abs_error_mm=err,
             expert_base_xyz_mm=vec_summary([r['p'] for r in E]),
             expert_pairwise_nearest_full_rotation_deg=summary([min(orientation_distance(r['R'],s['R']) for s in E if r is not s) for r in E]))
    for run,items in F.items():
        ordered=sorted(anchored,key=lambda r:np.linalg.norm(np.array(r['uv'])-items[0]['uv']))
        nearest=ordered[:3]
        paired_rotations=[rotation_parts(r,min(E,key=lambda s:orientation_distance(r['R'],s['R']))) for r in items]
        h=hull.equations
        inside=np.all(h[:,:2]@items[0]['uv']+h[:,2] <= 1e-5)
        fm=pose_summary(items)
        in_height=[r for r in items if exp['z_mm']['min']<=r['p'][2]<=exp['z_mm']['max']]
        def wall(t):
            return datetime.fromtimestamp((wall_offsets[run]+t)/1e9,timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
        counts={}
        for k in exp:
            vals=np.array([basis(r)[k] for r in items])
            refs=[basis(r)[k] for r in E if k in basis(r)]
            counts[k]=[int(np.sum(vals<min(refs))),int(np.sum(vals>max(refs)))]
        def deviations(ref,field_metrics=None):
            m=pose_summary(ref)
            observed=fm if field_metrics is None else field_metrics
            return {k:round(observed[k]['median']-m[k]['median'],3) for k in observed}
        interpolated=[dict(r,p=r['ip'],R=r['ir']) for r in items if r['ip'] is not None]
        expert_interpolated=[dict(r,p=r['ip'],R=r['ir']) for r in E]
        bracketed_rotation=[rotation_parts(r,min(expert_interpolated,key=lambda s:orientation_distance(r['R'],s['R']))) for r in interpolated]
        out['field'][run]=dict(n=len(items),unique_wrist_sequences=len({r['seq'] for r in items}),
                  wrist_beijing_span=[wall(items[0]['w']),wall(items[-1]['w'])],
                  same_day_z_overlap_n=len(in_height),
                  z_overlap_delta_to_anchored_expert_radial_median_mm=round(float(np.median([basis(r)['radial_mm'] for r in in_height])-exp['radial_mm']['median']),3) if in_height else None,
                  interpolation_sensitivity={
                      'n':len(interpolated),'expert_n':len(expert_interpolated),
                      'drop_unbracketed_only_delta':deviations(E,pose_summary([r for r in items if r['ip'] is not None])),
                      'resample_both_to_wrist_delta':deviations(expert_interpolated,pose_summary(interpolated)),
                      'resample_both_nearest_rotation_medians_deg':np.median(bracketed_rotation,axis=0).round(3).tolist()},
                  frame_key_sha256=digest([(r['id'],r['seq'],r['w']) for r in items]),metrics=fm,
                  base_xyz_mm=vec_summary([r['p'] for r in items]),timing=timing(items),
                  below_above_all_expert=counts,
                  delta_to_all_median=deviations(E),delta_to_nearest3_median=deviations(nearest),
                  nearest3_uv_distance_px=np.round([np.linalg.norm(np.array(r['uv'])-items[0]['uv']) for r in nearest],3).tolist(),
                  closest_single_delta=deviations(nearest[:1]),
                  block_inside_anchored_expert_uv_hull=bool(inside),
                  radial_mean_decomposition_all10=radial_components(items,anchored),
                  radial_mean_decomposition_nearest3=radial_components(items,nearest),
                  rotation_to_nearest_decomposition=dict(zip(('SO3_deg','approach_swing_deg','signed_flange_z_twist_deg'),vec_summary(paired_rotations))),
                  nearest_expert_full_rotation_deg=summary([min(orientation_distance(r['R'],s['R']) for s in E) for r in items]),
                  edge_minus_right_tip_px=summary([r['edge'] for r in items]))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('workspace',type=Path)
    p.add_argument('--private-rows',type=Path)
    args=p.parse_args()
    result=inspect(args.workspace,args.private_rows)
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
