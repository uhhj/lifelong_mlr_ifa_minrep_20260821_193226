"""Replay the existing station without access to cameras, CAN or the USB actuator."""
from pathlib import Path
import json
import socket
import sys
import tempfile
import time
from types import SimpleNamespace


def prohibit(event,args):
    if event=='socket.__new__' and args[1]==socket.AF_CAN:
        raise RuntimeError('No CAN during replay')
    if event=='open' and isinstance(args[0],str) and args[0].startswith(('/dev/video','/dev/tty','/dev/serial','/dev/bus/usb')):
        raise RuntimeError('No hardware during replay')


sys.addaudithook(prohibit)
from prepare_release import KEY, WT, read,write
station=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(station))
import numpy as np
import cv2
import torch
import runner
from capture import FrameArchive
from pure74_usb import StreamGripper
from ode_live import B1Predictor
from bus import bounded_target
from catalog import WORK
from b1_gripper import FRAME_CONFIRM_S


def test_dispatch(profile, start):
    commands=[]; widths=[];logs=[];events=[]
    trace=SimpleNamespace(record=lambda name,**fields:events.append(dict(event=name,**fields)))
    def arm_send(target,receipts):
        commands.append(target.copy())
        for cid in (341,342,343):
            receipts.append(cid)
    state=SimpleNamespace(active=False,ready=lambda _:None,observation_sample=lambda _:(start,{}))
    now=time.monotonic_ns()
    session=runner.Session(state,SimpleNamespace(command=arm_send),logs.append,now,b3_tracking=True,profile=profile)
    assert session.placement is None and session.finish is None and session.spatial_height_limit is not None
    assert session.checked_usb and session.pure and not session.aligned_b1
    usb=object.__new__(StreamGripper)
    usb.trace=trace;usb.last_target=None;usb.ready_after_ns=0
    usb.device=SimpleNamespace(set_gripper_distance=lambda w:widths.append(w) is None)
    usb.verify_feedback=lambda state=None:start[6]
    session.gripper=usb
    raw=start.copy();raw[0]+=.035;raw[6]-=5.3
    first=dict(stamp=now,q=start,p=raw,full=True,images={'model':'memory','scene':'memory'})
    session.requested=now;session.prediction(first,now)
    assert not commands and not widths and not events
    state.active=True
    session.started=now-60_000_000;session.last_sent=now-33_000_000;session.previous=start.copy()
    stamp=time.monotonic_ns()
    session.requested=stamp
    session.prediction(dict(first,stamp=stamp),stamp)
    row=logs[-1];assert row['ode_raw_target']==row['p']==raw
    assert len(commands)==len(widths)==1 and commands[0]==row['sent'] and widths==[row['sent'][6]]
    assert row['actuator_limit_delta']==[v-p for v,p in zip(commands[0],raw)] and row['pika_write_sent']
    assert -5.3<widths[0]-start[6]<0 and widths[0] not in (35,60)
    assert [e['event'] for e in events]==['arm_target_sent']*3+['pika_target_write_start','pika_target_write_end']
    assert all(e['prediction_ns']==stamp for e in events)
    for bad in ('feedback_review','stale','history','watchdog','height'):
        t=time.monotonic_ns();msg=dict(first,stamp=t,full=bad!='history')
        session.requested=t
        def fault(*args):
            raise ValueError('mock safety fault')
        usb.verify_feedback=fault if bad=='feedback_review' else lambda state=None:start[6]
        if bad=='watchdog':session.beat=t-500_000_001
        else:session.beat=t
        if bad=='height':session.spatial_height_limit=SimpleNamespace(check=fault)
        try:session.prediction(msg,t+100_000_001 if bad=='stale' else t)
        except (ValueError,RuntimeError):pass
        else:raise AssertionError(bad)
        assert len(commands)==len(widths)==1,bad
    return dict(preview_writes=0, limited_axes=[i for i,d in enumerate(row['actuator_limit_delta']) if abs(d)>1e-7],
                continuous_width_sent=True, trace_times_match=True,blocked=['feedback_review','stale','history','watchdog','height'])


def run():
    cv2.setNumThreads(1);torch.set_num_threads(4)
    assert list(runner.PROFILES)==[KEY]
    p=runner.PROFILES[KEY]
    assert p['sha256']==WT and p['limit_mode']=='log_limits' and p['end_mode']=='stop'
    assert not runner.uses_fixed_grip(KEY,p) and 'alignment' not in p
    assert (FRAME_CONFIRM_S,runner.FRESH_NS,runner.SAFETY_NS)==(.025,100_000_000,500_000_000)
    model=runner.load_policy(p)
    assert type(model) is B1Predictor and type(model.model).__module__=='spatial74_policy'
    data=WORK/p['dataset'];cache={k:np.load(data/(k+'.npy'),mmap_mode='r') for k in ('head_camera','wrist_camera','state','command')}
    episodes=read(data/'metadata.json')['episodes']
    windows=[];times=[]
    with torch.inference_mode():
        for ep,frac in ((0,.1),(11,.45),(24,.7),(49,.85),(50,.25),(73,.6)):
            e=episodes[ep];j=e['start']+int((e['stop']-e['start'])*frac)
            rg=slice(j-7,j+1);anchor=cache['command'][j-1].copy()
            frames=np.stack((cache['head_camera'][rg],cache['wrist_camera'][rg]),axis=1).transpose(0,1,3,4,2)
            state=cache['state'][rg].copy()
            model.history.clear()
            model.history.extend(zip(frames,state))
            cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
            begin=time.monotonic_ns()
            actual=model.plan(anchor)
            times.append((time.monotonic_ns()-begin)/1e6)
            obs={n:torch.tensor(cache[k][rg].copy(),device='cuda')[None].float().div(255)
                 for n,k in [('overhead','head_camera'),('wrist','wrist_camera')]}
            obs['agent_pos']=torch.tensor(state,device='cuda')[None]
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng)
            direct=model.model.predict_action(obs,a0=torch.tensor(anchor,device='cuda')[None],eps_center=True)['action'][0].cpu().numpy()
            err=np.abs(actual-direct)
            assert actual.shape==(8,7) and np.isfinite(actual).all() and err.max()<.0002
            windows.append(dict(episode=ep,fraction=frac,arm_max_error_rad=float(err[:,:6].max()),width_max_error_mm=float(err[:,6].max())))
    src,=(WORK/'policy_runs').glob('20261202_211631_*_B1-ode74-small-face-20261202.jsonl')
    inp=[json.loads(l) for l in (src.with_suffix('')/'inputs.jsonl').open()]
    active=[r for r in inp if r['mode_at_query']=='execute']
    warm=[r for r in inp if r['stamp']<active[0]['stamp']][-12:]
    model.history.clear();model.last_stamp=0;model.execution=None;model.chunk=None
    simulated=None;last=None;previous_time=0;latencies=[];history_stops=0;clipped=0
    with tempfile.TemporaryDirectory() as tmp, FrameArchive(Path(tmp)/'pairs') as archive:
        for row in warm+active:
            active_mode=row['mode_at_query']=='execute';stamp=row['stamp']
            frame=cv2.imread(str(src.with_suffix('')/row['images']['model']))
            assert frame.shape==(480,1280,3)
            photos=[frame[:,:640],frame[:,640:]]
            pair=[dict(image=im,**row['cameras'][k]) for im,k in zip(photos,('external','wrist'))]
            if last is not None and stamp-last>70_000_000:model.history.clear()
            if active_mode and simulated is None:simulated=row['q']
            query=dict(q=row['q'],feedback_ns=row['feedback_ns'],mode_at_query=row['mode_at_query'],
                       previous_sent=simulated if active_mode else None, previous_stamp=last,execution=1 if active_mode else 0)
            begin=time.monotonic_ns()
            action,ref=archive.predict(model,pair,model.prepare_views(photos),query,stamp)
            elapsed=(time.monotonic_ns()-begin)/1e6
            assert set(ref)=={'model','scene'}
            if active_mode:
                latencies.append(elapsed)
                if model.trace['ready']:
                    target=bounded_target(action,row['q'],simulated,(stamp-previous_time)/1e9,b3_tracking=True)
                    clipped+=int(target!=action);simulated=target
                else:history_stops+=1
            last=previous_time=stamp
    assert history_stops==1 and max(latencies)<100
    evidence=dict(profile=KEY,sha256=WT,manifest=p['manifest'],training_episodes=len(episodes),windows=windows,
                  installed_source=str(type(model.model).__module__),previous_run_frames=len(active),history_rejections=history_stops,
                  replay_limited_ticks=clipped,archive_max_ms=max(latencies),dispatch=test_dispatch(p,active[0]['q']))
    write(Path(sys.argv[2]),evidence)
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':run()
