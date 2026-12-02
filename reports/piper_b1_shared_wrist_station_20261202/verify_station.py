"""Exercise the installed predictor/archiver with saved frames and no device access."""
import json
from pathlib import Path
import socket
import sys
import tempfile
import time


def forbid(event,args):
    if event=='socket.__new__' and args[1]==socket.AF_CAN:
        raise RuntimeError('physical CAN is unavailable during replay')
    if event=='open' and isinstance(args[0],str) and args[0].startswith(('/dev/tty','/dev/video','/dev/serial','/dev/bus/usb')):
        raise RuntimeError('physical I/O is unavailable during replay')


sys.addaudithook(forbid)
import cv2
import numpy as np
import torch
from deploy import KEY,OLD,EVIDENCE,read,write
# When called after installation, resolve runtime modules from the installed directory.
runtime=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(runtime))
import runner
from capture import FrameArchive
from catalog import WORK
from b1_placement import B1Placement,CLOSE_MM
from relative_station_ik import pose
from wrist_cue import table_direction
from windows import IDS,session


def verify():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    profile=runner.PROFILES[KEY]
    assert runner.uses_fixed_grip(KEY,profile) and profile['end_mode']=='stop'
    assert (runner.FRESH_NS,runner.SAFETY_NS)==(100_000_000,500_000_000)
    assert profile['alignment']['spatial_envelope']==runner.PROFILES[OLD]['alignment']['spatial_envelope']
    guard=read(Path('shared_guard_check.json'))
    assert guard['preview_sends']==guard['low_target_sends']==0 and guard['gripper_intent_blocked']
    expected=read(Path('expected.json'))
    rows=[]; timing=[]
    livecheck='--installed' in sys.argv
    for i,sid in enumerate(IDS):
        model=runner.load_policy(profile)
        try:
            main,capture,index,sent=session(WORK,sid)
            stable=next(r['mono_ns'] for r in main if r['event']=='gripper_stable')
            observations=[r for r in sorted(index.values(),key=lambda r:r['stamp']) if r['stamp']<sent[0]['stamp']][-19:]
            checks={r['j']:r for r in expected[i]['windows']}
            sequence=observations+sent
            if livecheck:
                sequence=sequence[:19+70]
            placement=B1Placement()
            times=[];actions=[];last=0;closes=0;state_changes=0;prior=None
            with tempfile.TemporaryDirectory() as folder, FrameArchive(Path(folder)/'pairs') as archive:
                for n,record in enumerate(sequence):
                    j=n-len(observations); current=j>=0
                    stamp=record['stamp']; inp=index[stamp]; historic=inp['plan']
                    if j==-12:
                        model.locator.reset()
                    raw=cv2.imread(str(capture/record['images']['model']))
                    assert raw.shape==(480,1280,3)
                    frames=(raw[:,:640],raw[:,640:])
                    pair=[dict(image=im,**inp['cameras'][k]) for im,k in zip(frames,('external','wrist'))]
                    query=dict(q=record['q'],gripper_phase='approach',feedback_ns=inp['feedback_ns'],
                        previous_sent=historic.get('previous_sent') if current else None,
                        previous_stamp=last if current else None,execution=stable if current else 0,
                        mode_at_query='execute' if current else 'preview')
                    if j in checks or not current:
                        model.chunk=None
                    t0=time.monotonic_ns()
                    pixels=model.prepare_views(frames)
                    _,refs=archive.predict(model,pair,pixels,query,stamp)
                    ms=(time.monotonic_ns()-t0)/1e6
                    assert refs['model']==refs['scene']
                    last=stamp
                    if not current:
                        continue
                    times.append(ms)
                    if prior!=model.route and model.trace['ready']:
                        assert model.trace['chunk_stamp']==stamp
                        state_changes+=1
                    prior=model.route
                    goal=placement.next_goal(stamp,record['close_intent'],record['tip_xyz_mm'],
                        record['measured_at_send'][6],vision=model.visual)
                    closes+=int(goal==CLOSE_MM)
                    if j not in checks:
                        continue
                    truth=checks[j]; mode=model.trace['alignment']['arm_decision']
                    assert model.trace['chunk_stamp']==stamp and model.chunk.shape==(8,7)
                    xyz=record['tip_xyz_mm']; q=np.asarray(query['q'])
                    rotation=model.aligner.flange(np.degrees(q[:6]))[:3,:3]
                    right=table_direction(rotation,model.camera,'right')
                    goal_xy=pose(model.chunk[-1:,:6].astype(float),model.tip,model.dh)[0][0,:2]
                    value=float((goal_xy-np.asarray(xyz[:2]))@right)
                    error=abs(value-truth['new']['raw'])
                    row=dict(session=i+1,frame=j,mode=mode,expected_mode=truth['mode'],
                        error_mm=error,archive_ms=ms,shape=[8,7])
                    rows.append(row);actions.append(row)
                    if error>.015 or mode!=truth['mode']:
                        print('DIFFERENCE',row,flush=True)
                print('SESSION',sid,len(times),'ms',np.percentile(times,[50,95,99,100]).tolist(),
                      'over',sum(x>=100 for x in times),'mis',sum(r['error_mm']>.015 or r['mode']!=r['expected_mode'] for r in actions),
                      'virtual_closes',closes,flush=True)
                timing.append(dict(session=i+1,frames=len(times),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                    p99_ms=float(np.percentile(times,99)),max_ms=max(times),over100=sum(x>=100 for x in times),
                    closes=closes,changes=state_changes))
            assert closes==0
            # No cached approach target may carry into transport or release.
            q=query['q']
            for phase in ('closing','carrying','released'):
                last=stamp;stamp+=33_333_333
                query.update(gripper_phase=phase,previous_stamp=last,previous_sent=q)
                model.predict_recorded(pixels,query,stamp)
                assert model.closed and model.route==('after_close',phase) and not model.visual['aligned']
                assert not len(model.intent_widths)
        finally:
            model.close()
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    report=dict(profile=KEY,sha256=profile['sha256'],windows=rows,timing=timing,freshness_ns=runner.FRESH_NS,
                dispatch_guard_verified=True,replay_verified=False)
    path=Path('installed_replay.json' if livecheck else EVIDENCE)
    write(path,report)
    assert all(r['mode']==r['expected_mode'] and r['error_mm']<.015 for r in rows)
    assert all(r['over100']==0 for r in timing),timing
    assert livecheck or len(rows)==66
    report['replay_verified']=True
    write(path,report)


if __name__=='__main__':
    verify()
