"""Recompute the three fixed-input projections with Session and memory-only CAN and USB sinks.
Time, previous arm targets and observations come from the recorded sessions.
"""
from validate import *
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated, split_goal
from i2_m5_motion import blend_target
def compare(i,expected):
    x=np.load(ROOT/f'pred_{i}.npz')
    a=x['targets'];w=a[:,6]
    assert tensorhash(a[:,:6])==expected['axes'] and tensorhash(w.astype('<i8'))==expected['targets']
    assert tensorhash(x['parts'].astype('<i8'))==expected['phases']
    sys.path.insert(0,str(PLACE))
    db=dict(candidate=x['reference'])
    assert np.max(abs(a-db['candidate']))<.000001
    entries=[json.loads(b) for b in file(i).open('rb') if b.strip()]
    sent=[r for r in entries if r.get('sent')]
    start=next(r for r in entries if r['event']=='start')
    assert len(sent)==len(w)==[714,810,704][i]
    arm=[];usb=[];goals=[];targets=[];expected_targets=[]
    state=NS(active=True,ready=lambda t:None,observation_sample=lambda t:(m,row["measured_at_send_ns"]))
    sink=NS(command=lambda a,log:arm.append(a))
    sess=runner.Session(state,sink,lambda x:None,0,b3_tracking=True,profile=cfg)
    sess.gripper=NS(move=lambda goal:usb.append(goal) or now)
    sess.started=start['mono_ns']
    assert sess.i1_pika_usb17 and sess.m6 and sess.m5_open and runner.PROFILES[ID]==check_base(s)
    writes=[];last=None
    for j,row in enumerate(sent):
        now=row['mono_ns']
        m=row['measured_at_send']
        q=row['q']
        stamp=row['stamp']
        req=a[j].tolist()
        v=sent[j-1]['sent'] if j else start['initial']
        weight=0.
        part=int(x['parts'][j])
        sess.beat=now
        sess.requested=stamp
        sess.previous=v[:]
        sess.last_sent=sent[j-1]['mono_ns'] if j else start['mono_ns']
        dt=(now-sess.last_sent)/1.e9
        y=bounded_i1_target(req,m,v,dt,b3_tracking=True,arm_only=True)
        z=coordinated(v,blend_target(req,v,y,weight),q,req,weight)
        # Reference uses the saved offline six-axis proposal, not any measured substitute.
        nominal=db['candidate'][j].tolist()
        golden=bounded_i1_target(nominal,m,v,dt,b3_tracking=True,arm_only=True)
        expected_targets.append(coordinated(v,blend_target(nominal,v,golden,0.),q,nominal,0.))
        last=split_goal(runner.pika_binary_goal(cfg,req[6],m[6]),last,part,30)
        msg=dict(stamp=stamp,q=q,p=req,full=True,i1_plan=dict(m5_weight=weight,m6_stage=part),
                 gripper_at_image=row['gripper_at_image'])
        with patch.object(runner,'time',NS(monotonic_ns=lambda:now)):
            r=sess.prediction(msg,now)
        assert r['sent']==[*z,last] and arm[j]==[*z,0.] and r['pika_17_dispatch']['intent_mm']==last
        assert last==req[6] and last in (5,30,55)
        if r['pika_write_sent']:writes.append([j,int(last)])
        goals.append(int(last));targets.append(z)
    ix=[j for j in range(1,len(sent)) if goals[j]!=goals[j-1]]
    moves=[goals[j] for j in [0]+ix]
    baseline=expected['changes']
    delta=float(abs(np.asarray(targets)-np.asarray(expected_targets)).max())
    assert delta<.00002 and np.array_equal(goals,db['candidate'][:,6])
    assert not sess.target_fault and not sess.interrupted_send
    assert [list(pair) for pair in zip([0]+ix,moves)]==baseline
    assert [u for j,u in enumerate(usb) if j==0 or u!=usb[j-1]]==moves and len(arm)==len(sent)
    return dict(trial=i+1,windows=len(arm),indices=ix,goals=moves,simulated_usb_writes=len(usb),
                same_as_projection=True,usb_events=writes,max_error_rad=delta,axes=tensorhash(np.asarray(targets)),target_hash=tensorhash(np.asarray(goals,dtype='<i8')))
if __name__=='__main__':
    assert cfg==check_base(s)
    series=read(ROOT/'stage_preview.json')['windows']
    rows=[compare(i,h)for i,h in enumerate(series)]
    assert len(rows)==3 and sum(q['windows']for q in rows)==2228
    result=dict(profile=ID,mode='offline_fixed_observation',rows=rows,hardware_commands=0,
                runner=digest(s/RUN),adapter=digest(s/MODULE),source=digest(Path(__file__)))
    if (ROOT/'mock_dispatch.json').exists():
        assert result==read(ROOT/'mock_dispatch.json')
    else:record(ROOT/'mock_dispatch.json',result)
    print('PASS',len(rows),sum(q['windows']for q in rows),flush=True)
