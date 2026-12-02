"""Exercise the selected runtime and archive in isolation; all actuator targets are virtual."""
from collections import Counter
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import socket
import sys
import tempfile
import time


def offline(event,args):
    if event=='socket.__new__' and args[1]==socket.AF_CAN:
        raise RuntimeError('offline replay forbids CAN')
    if event=='open' and isinstance(args[0],str) and args[0].startswith(('/dev/video','/dev/tty','/dev/serial','/dev/bus/usb')):
        raise RuntimeError('offline replay forbids physical devices')


sys.addaudithook(offline)
from release import KEY,EVIDENCE,read,write
station=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(station))
import cv2
import numpy as np
import torch
import runner
from capture import FrameArchive
from b1_placement import B1Placement, CLOSE_MM
from b1_gripper import FRAME_CONFIRM_S
from b1_coupled_approach import EDGE_EIGHT_STEP_MM
from bus import bounded_target
from relative_station_ik import pose
from spatial_trial_guard import HeightLimit
from wrist_cue import table_direction


def records(path):
    return [json.loads(line) for line in path.open()]


def run_one(sid, expected_index, short):
    path,=(station.parent/'policy_runs').glob(sid+'_*_B1-ode74-*.jsonl')
    directory=path.with_suffix('')
    main=records(path)
    sent=[r for r in main if r.get('mode')=='execute' and 'sent' in r]
    inputs=records(directory/'inputs.jsonl')
    index={r['stamp']:r for r in inputs}
    warm=[r for r in inputs if r['stamp']<sent[0]['stamp']][-19:]
    stable=next(r['mono_ns'] for r in main if r['event']=='gripper_stable')
    if short:
        sent=sent[:20]
    static=expected_index is not None
    profile=runner.PROFILES[KEY]
    model=runner.load_policy(profile)
    assert type(model).__name__=='SmallFaceTrial'
    count=Counter(); times=[];windows=[]
    begins=None; endpoint=None; z_delta=None; virtual_closes=0
    pose_guard=HeightLimit(profile)
    placement=B1Placement()
    previous=sent[0]['q']
    last_send=stable
    last_stamp=None
    try:
        with ExitStack() as ctx:
            temp=ctx.enter_context(tempfile.TemporaryDirectory())
            archive=ctx.enter_context(FrameArchive(Path(temp)/'rgb'))
            for n,row in enumerate(warm+sent):
                j=n-len(warm)
                stamp=row['stamp']; r=index[stamp]
                if j>=0 and not static:
                    previous=r['plan']['previous_sent']
                query=dict(q=r['q'],feedback_ns=r['feedback_ns'],mode_at_query='execute' if j>=0 else 'preview',
                           execution=stable if j>=0 else 0,previous_sent=previous if j>=0 else None,
                           previous_stamp=last_stamp,gripper_phase='approach')
                frame=cv2.imread(str(directory/r['images']['model']))
                assert frame.shape==(480,1280,3)
                pair=[dict(image=im,**r['cameras'][k]) for im,k in zip((frame[:,:640],frame[:,640:]),('external','wrist'))]
                t0=time.monotonic_ns()
                pixels=model.prepare_views([p['image'] for p in pair])
                action, refs=archive.predict(model,pair,pixels,query,stamp)
                elapsed=(time.monotonic_ns()-t0)/1e6
                assert refs['scene']==refs['model']
                last_stamp=stamp
                if j<0:
                    continue
                times.append(elapsed)
                assert model.trace['ready'] and model.chunk.shape==(8,7)
                source=model.visual['source']
                count[source]+=1
                if source=='small_wrist_lateral':
                    assert not model.visual['aligned'] and not model.visual['full_xy'] and model.visual['edge_only']
                    assert model.route[0]=='wrist'
                if static:
                    q=r['q']
                    target=bounded_target(action,row['measured_at_send'],previous,(row['mono_ns']-last_send)/1e9,
                                          b3_tracking=True,arm_only=True)+[previous[6]]
                    pose_guard.check(target)
                    if begins is None and source=='small_wrist_lateral':
                        begins=j
                        assert j==expected_index and model.trace['offset']==0
                    if begins is not None and begins<=j<=begins+7:
                        assert source=='small_wrist_lateral' and model.trace['offset']==j-begins
                    if begins is not None and j==begins+7:
                        start,rot=pose(np.array(q)[None,:6],model.tip,model.dh)
                        finish,_=pose(np.array(target)[None,:6],model.tip,model.dh)
                        diff=finish[0]-start[0]
                        axis=table_direction(rot[0],model.camera,'right')
                        endpoint=float(diff[:2]@axis);z_delta=float(diff[2])
                        assert abs(endpoint-EDGE_EIGHT_STEP_MM)<.02 and abs(z_delta)<.02
                    if begins is None:
                        assert np.max(np.abs(np.asarray(action[:6])-q[:6]))<1e-6
                    previous=target
                    last_send=row['mono_ns']
                assert not static or source in ('unknown','small_wrist_lateral')
                if not static:
                    assert source!='small_wrist_lateral'
                if j==0 or (j==expected_index and static) or j==len(sent)-8:
                    windows.append(dict(session=sid,frame=j,source=source,chunk_ready=True))
                goal=placement.next_goal(stamp,bool(row['close_intent']),row['tip_xyz_mm'],
                                         row['measured_at_send'][6],vision=model.visual)
                virtual_closes+=int(goal==CLOSE_MM)
        assert not static or endpoint is not None
        assert not virtual_closes
        return dict(session=sid,frames=len(sent),sources=dict(count),first_small_frame=(begins+1 if static else None),
                    eighth_right_mm=endpoint,eighth_z_mm=z_delta,virtual_closes=virtual_closes,
                    archive_p95_ms=float(np.percentile(times,95)),archive_max_ms=max(times),
                    over100_ms=sum(x>=100 for x in times)),windows
    finally:
        model.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(4)
    profile=runner.PROFILES[KEY]
    assert runner.uses_fixed_grip(KEY,profile) and profile['end_mode']=='stop'
    assert (FRAME_CONFIRM_S,runner.FRESH_NS,runner.SAFETY_NS)==(.025,100_000_000,500_000_000)
    short='--installed' in sys.argv
    sessions=[];windows=[]
    for sid,ix in [('20261202_205126',2),('20261202_205421',3),('20261202_195144',None),
                   ('20261202_195428',None),('20261202_195620',None)]:
        report,verified=run_one(sid,ix,short)
        print(json.dumps(report),flush=True)
        sessions.append(report);windows.extend(verified)
    result=dict(profile=KEY,sha256=profile['sha256'],sessions=sessions,windows=windows,
                accepted=all(r['over100_ms']==0 for r in sessions))
    write(Path('installed.json' if short else EVIDENCE),result)
    assert result['accepted'], 'Inspect replay timing'
