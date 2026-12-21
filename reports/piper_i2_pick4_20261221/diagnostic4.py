"""Isolated, uninstalled logging change. No device object, surface process or communication endpoint."""
from field4 import *
from types import SimpleNamespace as NS
from unittest.mock import patch
import textwrap,types,tempfile
import runner
ERROR='Pika 实测开度超出绝对范围'
def shadow():
    original=(S/'runner.py').read_text()
    a='            if reductions:\n                row["tracking_reductions"]=reductions'
    b="""            except ValueError as exc:
                if self.i1_pika_usb17 and self.profile.get('incremental_i2') and str(exc)=='Pika 实测开度超出绝对范围':
                    # In-memory references only. No I/O or additional sampling before STOP.
                    self.target_fault=dict(event='pika_feedback_range', mono_ns=now, stamp=stamp,
                        previous_sent=self.previous, measured_at_send=measured, measured_at_send_ns=measured_ns,
                        width_mm=measured[6], gripper_at_image=msg.get('gripper_at_image'), prediction=msg['p'],
                        detail=str(exc))
                raise
"""
    c="if was_active and i1_pika_usb17 and profile.get('wrist_approach'):"
    e="if was_active and i1_pika_usb17 and (profile.get('wrist_approach') or profile.get('incremental_i2')):"
    assert original.count(a)==1 and original.count(c)==1
    src=original.replace(a,b+a).replace(c,e)
    folder=D/'private_shadow';folder.mkdir(exist_ok=True)
    target=folder/'runner_draft.py'
    assert not target.is_symlink()and folder.resolve().parent==D
    if target.exists():assert target.read_text()==src
    else:target.write_text(src)
    assert src.replace(b,'').replace(e,c)==original
    mod=types.ModuleType('offline_copy')
    mod.__file__=str(target)
    exec(compile(src,str(target),'exec'),mod.__dict__)
    # Run the actual unchanged STOP section and the new history branch with dummy sinks.
    cleanup=textwrap.dedent(src[src.index('            was_active=state.active'):src.index('            try: send(ui,dict(done=True,text=result))')])
    assert 'arm.stop()'in cleanup and 'gripper.request_off()'in cleanup
    return mod,compile(cleanup,'<offline_stop_with_history>','exec'),sha(target)
def cases():
    rows=lines(path(3));v=[x for x in rows if x.get('sent')]
    start=next(x for x in rows if x['event']=='start')
    return v[-1],v[-2],start,rows[-1]
def signal(row,request,phase):
    return dict(stamp=row['stamp'],q=row['q'],p=request,full=True,
        i1_plan=dict(m5_weight=0.,m6_stage=phase),gripper_at_image=row['gripper_at_image'])
def one(mod,stop,width,bad_history=False,can_fail=False,joint=False):
    r,prev,start,end=cases()
    t=r['mono_ns'];clock=NS(monotonic_ns=lambda:t)
    measured=r['measured_at_send'].copy();measured[6]=width
    if joint:measured[3]+=.26
    events=[];audit_rows=[]
    def record(x):
        audit_rows.append(x);events.append(x['event'])
    def stop_arm():
        events.append('stop')
        if can_fail:raise OSError('injected stop issue')
    def history(after):
        events.append('history')
        assert after==t-6_000_000_000
        if bad_history:raise OSError('injected unavailable')
        return [[r['measured_at_send_ns']['gripper_ns'],width,.1,-1.,-94.,64,21.,.24,30.,31.]]
    state=NS(active=True,observation_sample=lambda ts:(measured,r['measured_at_send_ns']),ready=lambda ts:None,status=None)
    def ack(state,after_stop):
        events.append('ack');state.status=(t,[0,1])
    arm=NS(stop=stop_arm,command=lambda q,sink:events.append('command'),drain=ack)
    grip=NS(request_off=lambda:events.append('off'),motor_history=history,move=lambda q:events.append('usb') or t)
    sess=mod.Session(state,arm,record,0,b3_tracking=True,profile=profile)
    sess.gripper=grip;sess.started=start['mono_ns'];sess.previous=prev['sent'].copy()
    sess.beat=t;sess.requested=r['stamp'];sess.last_sent=prev['mono_ns']
    msg=signal(r,r['p'],r['i1_plan']['m6_stage'])
    with patch.object(mod,'time',clock):
        try:ans=sess.prediction(msg,t)
        except ValueError as exc:
            fault=str(exc);code=type(exc).__name__
        else:
            assert 0<=width<=100 and not joint and ans['sent']==r['sent']
            return dict(reading=width,accepted=True,events=events,unchanged=True)
    assert not events
    if not joint:assert fault==ERROR
    with tempfile.TemporaryDirectory(dir=D)as scratch:
        out=Path(scratch)/'memory.jsonl'
        out.with_suffix('').mkdir()
        env=dict(state=state,session=sess,time=clock,gripper=grip,arm=arm,i1_pika_usb17=True,
             profile=profile,log=record,result=fault,outcome='aborted',path=out,json=json,SAFETY_NS=mod.SAFETY_NS)
        exec(stop,env)
        file=out.with_suffix('')/'pika_motor_history.json'
        if bad_history:assert not file.exists() and 'pika_motor_history_unavailable'in events
        else:
            y=read(file);assert y['rows'][0][:2]==[r['measured_at_send_ns']['gripper_ns'],width]
        assert events[0:2]==['stop','off']and events[-1]=='end'
        assert events.index('history')>events.index('off')
        if not can_fail:assert events.index('history')>events.index('ack')
        if not joint:
            f=audit_rows[-2]
            assert f['event']=='pika_feedback_range'and f['width_mm']==width
            assert f['measured_at_send_ns']==r['measured_at_send_ns'] and f['gripper_at_image']==r['gripper_at_image']
            assert f['previous_sent']==prev['sent'] and f['prediction']==r['p']
        else:assert audit_rows[-2]['event']=='target_guard_fault'
        json.dumps(audit_rows,allow_nan=False)
    return dict(reading=width,accepted=False,exception=code,events=events,unchanged=True)
def check():
    seed(24,False);meta=audit();draft,stop,h=shadow();r,_,_,end=cases()
    runs=[]
    for u in [-.1,0.,r['measured_at_send'][6],100.,100.1]:
        val=one(draft,stop,u)
        if 0<=u<=100:assert one(runner,stop,u)==val
        runs.append(val)
    runs+=[one(draft,stop,-.2,bad_history=True),one(draft,stop,-.3,can_fail=True),one(draft,stop,10.,joint=True)]
    assert ERROR in end['detail'] and not (path(3).with_suffix('')/'pika_motor_history.json').exists()
    assert meta==audit()
    save('diagnostic',dict(real_last_valid=r['measured_at_send'][6],at_image=r['gripper_at_image']['width_mm'],
        preceding_sensor_ms=(r['measured_at_send_ns']['gripper_ns']-r['gripper_at_image']['stamp_ns'])/1e6,
        unavailable=True,draft=h,before=sha(S/'runner.py'),draft_installed=False,
        hardware=0,tests=runs,after=sha(S/'runner.py')))
    log('PASS',h)
if __name__=='__main__':check()
