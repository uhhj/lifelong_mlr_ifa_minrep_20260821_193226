"""Hardware-free runner exercise with in-memory camera and link doubles."""
from prepare import *
from types import SimpleNamespace
class Finished(Exception): pass

def test(station,trial,work):
    sys.path[:0]=[str(trial),str(station),str(station.parent),str(station.parents[1]/'synchronized_capture')]
    import runner as r
    from i1_schedule import stamp_of
    assert r.HERE==trial
    p=r.PROFILES[KEY]
    original=read(station/'profiles.json')
    candidate=read(trial/'profiles.json')
    assert [k for k in candidate if original.get(k)!=candidate[k]]==[KEY]
    assert p['obs55_reacquire'] and r.uses_i1_pika_usb17(p)
    assert [r.pika_binary_goal(p,x,30) for x in [30,55]]==[30,55]
    assert r.SAFETY_NS==500_000_000
    base=2_000_000_000
    session=SimpleNamespace(state=SimpleNamespace(active=True,ready=lambda x:None),
        started=base,predicted=base,beat=base,profile=p,handoff_deadline_ns=None,
        binary_active=False,grip_settling=False,native_i1=True,last_sample=0,requested=base)
    r.Session.watchdog(session,base+499_999_999)
    session.beat=base+500_000_000
    try:r.Session.watchdog(session,base+500_000_000)
    except RuntimeError as e:assert '500' in str(e)
    else:raise AssertionError('lost watchdog')
    try:r.Session.prediction(session,dict(stamp=base,p=[0]*7,q=[0]*7,full=False),base+1)
    except ValueError as e:assert '八帧' in str(e)
    else:raise AssertionError('incomplete accepted')
    cases=[]
    for side,missing,recover in [(0,[9],True),(1,[9],True),(1,[9,14],True),(0,list(range(9,26)),True),(1,[9],False),(0,[],True)]:
        history=[[],[]]
        writes=[]
        dt=33333333
        def advance():
            nonlocal seq
            seq+=1
            if seq>24:raise Finished()
            for cam in (0,1):
                if cam==side and seq in missing:continue
                history[cam].append(dict(sequence=len(history[cam])+1,host_monotonic_ns=base+seq*dt+cam))
        seq=0
        for _ in range(8):advance()
        cameras=[SimpleNamespace(frames=lambda i=i:history[i]) for i in range(2)]
        r.time=SimpleNamespace(monotonic=lambda:seq*dt/1e9,monotonic_ns=lambda:base+seq*dt+20,sleep=lambda _:advance())
        def send(link,msg):
            if msg['op']=='predict':
                writes.append([seq,msg['full']])
                advance()
        r.send=send
        r.receive=lambda link:dict(q=[0]*7,execution=1,feedback_ns=base+seq*dt)
        flag=[]
        def predict(model,window,query):
            if query.get('real_window_recovery'):
                assert stamp_of(window[0])>base+max(missing)*dt+1 and len(window)==8
                flag.append(seq)
            model.history=window
            return [0]*7,{}
        model=SimpleNamespace(prepare_views=None,history=[],trace={})
        try:r.infer_loop(None,cameras,model,SimpleNamespace(predict=predict),i1_native=True,recover=recover)
        except Finished:pass
        if recover:
            assert all(full for _,full in writes)
            assert flag==([max(missing)+8] if missing and max(missing)+8<=24 else [])
            expected=[8]+list(range(max(missing)+8 if missing else 9,25))
            assert [a for a,b in writes]==expected,(writes,expected)
        else:assert writes[1]==[10,False]
        cases.append(dict(side=side,missing=missing,enabled=recover,recovered=flag,outputs=len(writes)))
    result=dict(scenarios=cases,watchdog_ms=500,short_refused=True,profile_changes=1,targets=[30,55],
                adapter_sha={k:digest(trial/k) for k in ['runner.py','i1_policy.py','p0_rgb.py','reacquire.py','profiles.json']})
    save(work/'integration.json',result)
    print('runner ok',flush=True)
if __name__=='__main__':test(*map(Path,sys.argv[1:4]))
