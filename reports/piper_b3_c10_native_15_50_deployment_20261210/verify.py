"""Validate the deployed mapping without opening a CAN or USB device."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

def run(station,logs):
    sys.path.insert(0,str(station))
    import runner
    from bus import DRIVES,TargetGuardFault
    from i1_native_can import I1CanArm,I1CanState
    key='B3-Drawer-C10-20261210'
    cfg=runner.PROFILES[key]
    mapping=cfg['native_gripper_binary']
    assert cfg['gripper_transport']=='piper_native_can' and not runner.uses_i1_pika_usb17(cfg)
    assert [k for k,v in runner.PROFILES.items() if 'native_gripper_binary' in v]==[key]
    assert hashlib.sha256((station.parent/cfg['checkpoint']).read_bytes()).hexdigest()==cfg['sha256']
    cases=[(49.,51.,15.),(49.,48.,50.),(49.,49.,50.),(50.,60.,50.),(51.,60.,50.),(49.999,50.,15.),(48.88047,48.9,15.)]
    for pred,fb,want in cases:
        assert runner.native_binary_goal(mapping,pred,fb)==want
    summary={}
    for stamp in ('185124','185250','185443'):
        path,=logs.glob(f'20261210_{stamp}_*{key}.jsonl')
        events=[json.loads(raw) for raw in path.read_bytes().splitlines()]
        start=next(r for r in events if r['event']=='start')
        rows=[r for r in events if r.get('mode')=='execute' and r.get('sent')]
        assert events[0]['policy']['sha256']==cfg['sha256']
        t0=start['mono_ns'];initial=start['initial'];jaws=[]
        class Arm:
            command=I1CanArm.command
            interface=SimpleNamespace(JointCtrl=lambda *args:None,GripperCtrl_V3=lambda width,*args:jaws.append(width))
            def _call(self,receipt,count,fn,*args):
                fn(*args)
                receipt.extend([0x155,0x156,0x157] if count==3 else [0x159])
            def start_joint_mode(self):pass
        state=I1CanState(t0-2_000_000_000)
        session=runner.Session(state,Arm(),lambda row:None,t0,profile=cfg,b3_tracking=True)
        clock=SimpleNamespace(now=t0)
        clock.monotonic_ns=lambda:clock.now
        def feed(now,values):
            state.status=(now,bytes((1,0,1,0,0,0,0,0)))
            state.drives.update({i:(now,0x40) for i in DRIVES})
            state.joints.append((now,now,values[:6]))
            state.widths.append((now,values[6],0x40,None))
        def submit(e):
            clock.now=session.beat=e['mono_ns']
            session.requested=e['stamp']
            return session.prediction({k:e[k] for k in ('stamp','q','p','full','images')},clock.now)
        # Preview all archived frames without actuators.
        inputs_disagree=0
        with patch.object(runner,'time',clock):
            for e in rows:
                result=submit(e)
                p=e['p'][6];w=e['q'][6]
                assert result['native_can_requested_mm']==(15. if p<50. and p<w else 50.)
                assert result['mode']=='preview' and result.get('sent') is None
                inputs_disagree+=int((p<50. and p<w)!=(p<50. and p<e['measured_at_send'][6]))
        assert not jaws
        state=I1CanState(t0-2_000_000_000)
        session=runner.Session(state,Arm(),lambda row:None,t0,profile=cfg,b3_tracking=True)
        with patch.object(runner,'time',clock):
            feed(t0,initial)
            clock.now=t0;session.requested=session.beat=t0
            session.prediction(dict(stamp=t0,q=initial,p=initial,full=True,images={}),t0)
            session.begin(t0)
            nearest_idx={'185124':92,'185250':73,'185443':88}[stamp]
            selected=None;stop=None;corrected=0
            for i,e in enumerate(rows):
                now=e['mono_ns'];fb=e['measured_at_send']
                feed(now,fb)
                p=e['p'][6]; expected=15. if p<50. and p<fb[6] else 50.
                try:
                    result=submit(e)
                except TargetGuardFault:
                    assert session.target_fault['native_can_requested_mm']==expected
                    stop=i;break
                assert result['native_can_requested_mm']==expected
                assert result['sent'][:6]==e['sent'][:6]
                assert result['p']==result['ode_raw_target']==e['p']
                assert result['sent_ids']==[0x155,0x156,0x157,0x159] and not result.get('pika_write_sent')
                assert jaws[-1]==round(result['native_can_target_mm']*1000)
                corrected+=int((p<50. and p<e['q'][6])!=(expected==15.))
                if i==nearest_idx:selected=result['native_can_target_mm']
        assert stop is not None and selected is not None
        summary[stamp]=dict(preview_frames=len(rows),fake_dispatches=len(jaws),stop_index=stop,
                           at_nearest_mm=round(selected,5),min_encoded_mm=min(jaws)/1000,
                           differing_feedback_decisions_tested=corrected,record_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return dict(runs=summary,boundary_cases=len(cases),weight=cfg['sha256'],other_profiles=len(runner.PROFILES)-1)

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]))))
