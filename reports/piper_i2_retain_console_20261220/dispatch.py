"""Recompute the eight fixed-input projections with Session and memory-only CAN and USB sinks.
Time, previous arm targets and observations come from the recorded sessions.
"""
from validate import *
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated, split_goal
from i2_m5_motion import blend_target
def compare(i,expected):
    f=BUNDLE/f'archive_{i}.pt'
    assert digest(f)==expected
    refdata=torch.load(f,weights_only=True,map_location='cpu')
    fixed=read(BUNDLE/'final_fixed.json')
    index=BUNDLE/'final_fixed_private.pt'
    assert digest(index)==fixed['raw']
    db=torch.load(index,weights_only=True,map_location='cpu')
    w=db[f'{i}_new_w'].numpy()
    route=np.maximum.accumulate(w==5)
    entries=[json.loads(b) for b in file(i).open('rb') if b.strip()]
    sent=[r for r in entries if r.get('sent')]
    start=next(r for r in entries if r['event']=='start')
    assert len(sent)==len(w)==SOURCES[i][3]
    arm=[];usb=[];goals=[];targets=[]
    state=NS(active=True,ready=lambda t:None,observation_sample=lambda t:(m,t))
    sink=NS(command=lambda a,log:arm.append(a))
    sess=runner.Session(state,sink,lambda x:None,0,b3_tracking=True,profile=cfg)
    sess.gripper=NS(move=lambda goal:usb.append(goal) or now)
    sess.started=start['mono_ns']
    assert sess.i1_pika_usb17 and sess.m6 and sess.m5_open and runner.PROFILES[ID]==check_base(s)
    last=None
    for j,row in enumerate(sent):
        now=row['mono_ns']
        m=row['measured_at_send']
        q=row['q']
        stamp=row['stamp']
        req=refdata['sustain' if route[j] else 'steady'][j].tolist()+[float(w[j])]
        v=sent[j-1]['sent'] if j else start['initial']
        weight=0.
        part=int(db[f'{i}_new_stage'][j])
        sess.beat=now
        sess.requested=stamp
        sess.previous=v[:]
        sess.last_sent=sent[j-1]['mono_ns'] if j else start['mono_ns']
        dt=(now-sess.last_sent)/1.e9
        y=bounded_i1_target(req,m,v,dt,b3_tracking=True,arm_only=True)
        z=coordinated(v,blend_target(req,v,y,weight),q,req,weight)
        last=split_goal(runner.pika_binary_goal(cfg,req[6],m[6]),last,part,30)
        msg=dict(stamp=stamp,q=q,p=req,full=True,i1_plan=dict(m5_weight=weight,m6_stage=part),
                 gripper_at_image=row['gripper_at_image'])
        with patch.object(runner,'time',NS(monotonic_ns=lambda:now)):
            r=sess.prediction(msg,now)
        assert r['sent']==[*z,last] and arm[j]==[*z,0.] and r['pika_17_dispatch']['intent_mm']==last
        assert last==req[6] and last in (5,30,55)
        goals.append(int(last));targets.append(z)
    ix=[j for j in range(1,len(sent)) if goals[j]!=goals[j-1]]
    moves=[goals[j] for j in [0]+ix]
    baseline=fixed['replay'][i]['new']['changes']
    assert [list(pair) for pair in zip([0]+ix,moves)]==baseline
    assert [u for j,u in enumerate(usb) if j==0 or u!=usb[j-1]]==moves and len(arm)==len(sent)
    return dict(trial=i+1,windows=len(arm),indices=ix,goals=moves,simulated_usb_writes=len(usb),
                same_as_projection=True,axes=tensorhash(np.asarray(targets)),target_hash=tensorhash(np.asarray(goals,dtype='<i8')))
if __name__=='__main__':
    assert cfg==check_base(s)
    series=read(BUNDLE/'archive_private.json')
    rows=[compare(i,h['cache'])for i,h in enumerate(series)]
    assert len(rows)==8 and sum(q['windows']for q in rows)==2161
    result=dict(profile=ID,mode='offline_fixed_observation',rows=rows,hardware_commands=0,
                runner=digest(s/RUN),adapter=digest(s/MODULE),source=digest(Path(__file__)))
    if (ROOT/'mock_dispatch.json').exists():
        assert result==read(ROOT/'mock_dispatch.json')
    else:record(ROOT/'mock_dispatch.json',result)
    print('PASS',len(rows),sum(q['windows']for q in rows),flush=True)
