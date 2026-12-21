"""Check the scoped diagnostics using dummy endpoints, including the existing STOP path."""
from validate import *
import textwrap, tempfile
profile=cfg
D=ROOT
ERROR='Pika 实测开度超出绝对范围'
def cleanup_code():
    src=(s/RUN).read_text()
    # Run the actual unchanged STOP section and the inherited history branch with dummy sinks.
    cleanup=textwrap.dedent(src[src.index('            was_active=state.active'):src.index('            try: send(ui,dict(done=True,text=result))')])
    assert 'arm.stop()'in cleanup and 'gripper.request_off()'in cleanup
    return runner,compile(cleanup,'<offline_stop_with_history>','exec'),digest(s/RUN)
def cases():
    rows=lines(file(0));v=[x for x in rows if x.get('sent')]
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
    meta=all_hash(s);draft,stop,h=cleanup_code();r,_,_,end=cases()
    runs=[one(draft,stop,u)for u in [-.1,0.,r['measured_at_send'][6],100.,100.1]]
    runs+=[one(draft,stop,-.2,bad_history=True),one(draft,stop,-.3,can_fail=True),one(draft,stop,10.,joint=True)]
    assert ERROR in end['detail']
    assert meta==all_hash(s)
    assert [v['accepted'] for v in runs]==[False,True,True,True,False,False,False,False]
    result=dict(tests=runs,runner=h,hardware_commands=0,source=digest(Path(__file__)))
    if (ROOT/'diagnostic.json').exists():assert result==read(ROOT/'diagnostic.json')
    else:record(ROOT/'diagnostic.json',result)
    print('PASS diagnostic',len(runs),flush=True)
if __name__=='__main__':check()
