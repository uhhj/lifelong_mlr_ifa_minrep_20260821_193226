"""Reconstruct three B1 trials from saved telemetry and synchronized RGB pairs."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import runpy
import numpy as np

SESSIONS = ('20261202_195144_3239719', '20261202_195428_3240347', '20261202_195620_3240574')
KEY = 'B1-ode74-relative-20261202'


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    return {k:float(f(values)) for k,f in (('min',np.min),('median',np.median),('max',np.max))}


def examine(work, prefix, gate_map, fk, output, images):
    log = work/'policy_runs'/f'{prefix}_{KEY}.jsonl'
    capture = log.with_suffix('')
    main = read_rows(log)
    inputs = {r['stamp']:r for r in read_rows(capture/'inputs.jsonl')}
    usb = read_rows(capture/'pika.jsonl')
    header,end = main[0],main[-1]
    cfg = header['policy']
    tip = cfg['alignment']['spatial_envelope']['flange_tip_mm']
    far = -np.array(cfg['alignment']['relative']['axes_base_xy'][1])
    right = -np.array(cfg['alignment']['relative']['axes_base_xy'][0])
    def tcp(x):
        a=fk(np.rad2deg(np.asarray(x)[:6]))
        return a[:3,3]+a[:3,:3]@tip
    def wall(t):
        return datetime.fromtimestamp((header['wall_ns']+t-header['mono_ns'])/1e9,
                      timezone(timedelta(hours=8))).strftime('%H:%M:%S.%f')[:-3]
    stable=next(r['mono_ns'] for r in main if r['event']=='gripper_stable')
    stop=next(r for r in usb if r['event']=='stop_requested')
    sent=[r for r in main if r.get('mode')=='execute' and 'sent' in r]
    assert all(r['mode']=='execute' for r in main if 'sent' in r)
    assert Counter(r['prediction_ns'] for r in usb if r['event']=='arm_target_sent')==Counter({r['stamp']:3 for r in sent})
    plans={}; points=[]
    for r in sent:
        t=r['stamp']; i=inputs[t]; trace=i['plan']; g=r['grasp_alignment']
        q=tcp(r['q']); target=tcp(r['sent']); raw=tcp(r['p'])
        assert np.allclose(q,r['tip_xyz_mm']) and abs(target[2]-r['spatial_target_height_mm'])<1e-5
        board=np.r_[g['block_uv'],1.]@gate_map
        off=board-q[:2]
        d=float(np.linalg.norm(off))
        sp=g.get('spatial_grasp')
        assert (d<=20)==(sp is not None)
        stamp=trace['chunk_stamp']; p=trace['alignment']['relative_position']
        size=np.max(np.abs(np.rad2deg(np.array(r['sent'][:6])-r['p'][:6])))
        if stamp==t:
            h=np.array(p['block_minus_jaw_xy_mm'])
            plans[stamp]=dict(t=(t-stable)/1e9, far=p['far_offset_mm'],step=p['eighth_step_far_mm'],
                              d=float(np.linalg.norm(h)),gain=p['eighth_step_distance_reduction_mm'],
                              target_xy=(q[:2]+h).tolist(),diff=float(np.linalg.norm(off-h)))
        points.append(dict(t=(t-stable)/1e9, dist=d,far=float(off@far), side=float(off@right),
            z=float(q[2]), xy=q[:2].tolist(), block_xy=board.tolist(), uv=g['block_uv'], cmd=target.tolist(), raw=raw.tolist(),
            step_in_plan=trace['offset'], clip_deg=float(size), target_feedback_xy=float(np.linalg.norm(target[:2]-q[:2])),
            intent=bool(r['close_intent']),aligned=g['aligned'],near=sp is not None,
            wrist=bool(g['wrist_box']), wrist_phase=sp['phase'] if sp else None))
    a=np.array([p['dist'] for p in points]); zs=np.array([p['z'] for p in points])
    n=len(points); intent=[j for j,p in enumerate(points) if p['intent']]
    first=intent[0] if intent else n-1
    selected={'start':0,'closest':int(a.argmin()),'first_intent':first,'lowest':int(zs.argmin()),'end':n-1}
    timed={**{str(t):int(np.argmin([abs(v['t']-t) for v in points])) for t in (.5,1.,1.5,2.,2.5,3.,4.,5.)},**selected}
    def summary(j):
        p=points[j]
        return {k:p[k] for k in ('t','dist','far','side','z','xy','block_xy','uv','target_feedback_xy','intent','near','wrist','wrist_phase')}
    files={}
    if images:
        import cv2
        frames=[]
        for name,k in selected.items():
            src = capture/sent[k]['images']['scene']
            pair=cv2.imread(str(src)); assert pair.shape==(480,1280,3)
            files[name]=digest(src)
            # Draw the detector mark on the overhead copy only. Wrist images are untouched.
            uv=points[k]['uv']
            cv2.drawMarker(pair,tuple(np.round(uv).astype(int)),(255,0,255),cv2.MARKER_CROSS,16,2)
            for_camera=cv2.resize(pair,(768,288),interpolation=cv2.INTER_AREA)
            tile=cv2.copyMakeBorder(for_camera,24,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(tile,f"{prefix[9:15]} {name} t={points[k]['t']:.2f} d={a[k]:.1f} z={zs[k]:.1f}",(6,17),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1)
            frames.append(tile)
        cv2.imwrite(str(output/f'{prefix}.jpg'),np.vstack(frames),[cv2.IMWRITE_JPEG_QUALITY,89])
    else:
        files={name:digest(capture/sent[k]['images']['scene']) for name,k in selected.items()}
    pl=list(plans.values())
    assert pl
    ph=Counter(str(p['wrist_phase']) for p in points if p['near'])
    target=np.array([p['cmd'] for p in points]); qxy=np.array([p['xy'] for p in points]); boards=np.array([p['block_xy'] for p in points])
    repro=np.array([p['target_xy'] for p in pl])
    travel=qxy-qxy[0];fixed=np.linalg.norm(qxy-boards[0],axis=1)
    plc=[p for p in pl if p['t']>=points[first]['t']]
    zeros=[f['width_mm'] for u in usb if u['event']=='pika_usb_read' for f in u['frames'] if stable<=f['rx_ns']<=stop['mono_ns']]
    return dict(session=prefix, started=wall(stable),stopped=wall(stop['mono_ns']), sha=cfg['sha256'],n=n,
        intent=len(intent), intent_aligned=sum(points[j]['aligned'] for j in intent),aligned=sum(p['aligned'] for p in points),
        near=sum(p['near'] for p in points),near_intent=sum(points[j]['near'] for j in intent), near_phases=ph,
        wrist_box=sum(p['wrist'] for p in points), distinct_plans=len(pl), first_plan=pl[0], last_plan=pl[-1],
        model_gate_target_delta_mm=stats([p['diff'] for p in pl]),plan_positive=sum(p['gain']>0 for p in pl),
        plan_after_intent=len(plc),plan_after_intent_gain=stats([p['gain'] for p in plc]) if plc else None,
        measured_far_travel_mm=stats(travel@far), far_travel_at_end=float(travel[-1]@far), lateral_travel_at_end=float(travel[-1]@right),
        gate_block_excursion_mm=float(np.max(np.linalg.norm(boards-boards[0],axis=1))),
        policy_block_excursion_mm=float(np.max(np.linalg.norm(repro-repro[0],axis=1))),
        distance_to_initial_block_mm=dict(start=float(fixed[0]),best=float(fixed.min()),end=float(fixed[-1])),
        clipped_frames=sum(p['clip_deg']>.001 for p in points),clip_deg_max=max(p['clip_deg'] for p in points),
        step7_or_later=sum(p['step_in_plan']>=6 for p in points),target_feedback_xy_mm=stats([p['target_feedback_xy'] for p in points]),
        cmd_z_min=float(target[:,2].min()), out_of_range_targets=0 if target[:,2].min()>=cfg['alignment']['spatial_envelope']['minimum_tcp_z_mm'] else 1,
        width_range=stats(zeros),pika_goals=sum(u['event']=='pika_target_sent' for u in usb),
        negative_or_zero_width=sum(z<=0 for z in zeros),pika_dropped=usb[-1]['dropped_reads'], arm_ack=stop['arm_ack'],
        pika_disabled=stop['pika_disabled'],detail=end['detail'], landmarks={name:summary(k) for name,k in timed.items()},
        source_sha256={'main':digest(log),'inputs':digest(capture/'inputs.jsonl'),'pika':digest(capture/'pika.jsonl'),'images':files})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--images', action='store_true')
    a=parser.parse_args()
    cal=a.work/'piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json'
    assert digest(cal)=='b005c51551290b6d23f5991f0c94065eb9cb516f9ff5ba7515c8c71dbf00721a'
    geom=a.work/'offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py'
    assert digest(geom)=='c2ac80c85cd047257f87824a3660c96a889a69ec2a55419bf52ff65f7ef7325d'
    mat=np.array(json.loads(cal.read_bytes())['overhead_matrix'])
    fk=runpy.run_path(str(geom))['flange']
    out=[examine(a.work,p,mat,fk,a.output,a.images) for p in SESSIONS]
    (a.output/'evidence.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    for r in out:
        print(r['started'],r['n'],r['intent'],r['near'],r['near_intent'],r['aligned'],r['pika_goals'],
              [(k,round(r['landmarks'][k]['dist'],1), round(r['landmarks'][k]['z'],1)) for k in ('start','closest','first_intent','lowest','end')])


if __name__=='__main__':
    main()
