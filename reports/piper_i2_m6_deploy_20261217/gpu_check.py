"""GPU + mock I/O. Replay all four sessions through the station methods."""
from stage_m6 import *
import time,struct
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(U))
from inputs import *
import runner,torch
sys.path.insert(1,str(OFF))
from candidate import Adapt
from replay import preserve, bounded_i1_target,blend_target
from i2_m6_motion import split_goal
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.22)
def packet_test(station):
    import pika_usb17 as usb
    from pika17_guard.boundary import width
    link=usb.SerialLink(None)
    link.fd=-1
    frames=[]
    def record(fd,data):
        assert fd==-1
        frames.append(data)
        return len(data)
    with patch.object(link,'open',return_value=None),patch.object(usb.os,'write',side_effect=record):
        for goal in [55,5,55,30,55]:link.request(dict(op='move',width_mm=goal))
    assert frames==[usb.POSITION[k]for k in (55,5,55,30,55)]
    decoded=[]
    for packet in frames:
        cmd,rad,tail=struct.unpack('<Bf2s',packet)
        assert cmd==0x17 and tail==b'\r\n'
        decoded.append(round(width(rad),5))
    assert all(abs(x-y)<.021 for x,y in zip(decoded,[55,5,55,30,55]))
    return decoded



def test():
    p=runner.PROFILES[KEY]
    assert p['duration']==23 and runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(KEY,p)
    assert {k:v for k,v in p.items()if k!='field_m6'}==dict(runner.PROFILES[OLD],version=p['version'])
    assert sha(s.parent/p['field_m5']['bank'])==p['field_m5']['sha256']
    assert [runner.pika_binary_goal(p,g,5.)for g in (5,49.99,50,55)]==[5,5,55,55]
    assert runner.Session(None,None,None,0,profile=runner.PROFILES[OLD]).m6 is None
    decoded=packet_test(s)
    bank=dict(np.load(s.parent/p['field_m5']['bank']))
    net=runner.load_policy(p)
    assert net.__class__.__name__=='M6Predictor'
    print('loaded',flush=True)
    lat=[]
    fields=[]
    cases=read(SPLIT/'evidence.json')['runs']
    for k,episode in enumerate(cases,1):
        f,=[f for f in logs.glob('20261217_*'+OLD+'.jsonl') if sha(f)==episode['sha']]
        gold=episode['recorded']
        r,start,a,h=get(f)
        cache=dict(np.load(OFF/f'run{k}.npz'))
        state0=NS(active=True,ready=lambda now:None,observation_sample=lambda now:(sample,now))
        usb=[]; arm=[]
        session=runner.Session(state0,NS(command=lambda v,log:arm.append(v)),lambda row:None,0,b3_tracking=True,profile=p)
        session.started=session.last_sent=start['mono_ns']
        session.previous=start['initial']
        session.gripper=NS(move=lambda goal:usb.append((j,goal))or action['send_started_ns'])
        prev=None
        net.reset_history()
        independent=None
        frame_cache={}
        last=np.array(start['initial']);corrected=[]
        target_err=[]; raw_err=[]; submitted=[]
        events=[]
        blocks=0
        for j,(action,row) in enumerate(zip(a,h)):
            win=row['window']
            stamps=[z['stamp']for z in win]
            seq=[tuple(z['cameras'][cam]['sequence']for cam in ('external','wrist'))for z in win]
            for w in win:
                if w['stamp'] not in frame_cache:
                    frame_cache[w['stamp']]=rgb(f,dict(window=[w]))[0]
            x=np.stack([frame_cache[o['stamp']]for o in win])
            i=row['plan']['offset']
            query=dict(q=row['q'],state_rows=row['plan']['state_rows'],mode_at_query='execute',execution=1,
                       previous_sent=session.previous,previous_stamp=prev)
            tick=time.perf_counter()
            y=net.predict_window(x.transpose(0,1,3,4,2),query,stamps,seq)
            ms=(time.perf_counter()-tick)*1000
            assert net.trace['offset']==i and net.trace['policy_stage']=='M6'
            if i==0:
                lat.append(ms)
                z=cache['starts']
                end=z[blocks+1] if blocks+1<len(z)else len(a)
                ob=cache['q'][j].astype('f').astype(float)
                if independent is None or cache['reset'][blocks]:
                    independent=Adapt(bank,ob,x)
                kind=cache['kind'][blocks];phase=cache['phase'][blocks]
                ref=independent.plan(ob,cache['clean'][blocks],cache['wrist'][blocks],kind,phase)
                weight=max(independent.urgency,(phase[0]+phase[1])*kind[0])
                if net.trace['m6_repaired']:corrected.append(j)
                initial=j
                blocks+=1
            base=ref[i]
            independent.acknowledge(base[6])
            raw_err.append(float(np.max(abs(base-y))))
            assert y[6]==action['p'][6]
            sample=action['measured_at_send']
            prev=stamps[-1]
            now=action['mono_ns']
            session.beat=now
            session.requested=prev
            msg=dict(stamp=prev,q=row['q'],p=y,full=True,i1_plan=dict(m5_weight=net.trace['m5_weight'],m6_stage=net.trace['m6_stage']),gripper_at_image=action['gripper_at_image'])
            with patch.object(runner,'time',NS(monotonic_ns=lambda:action['send_started_ns'])):
                log=session.prediction(msg,now)
            limited=bounded_i1_target(base,sample,last,cache['dt'][j],b3_tracking=True,arm_only=True)
            v=preserve(last,np.asarray(blend_target(base,last,limited,weight)),cache['q'][j],base,weight)
            last=np.r_[v,base[6]]
            target_err.append(float(np.max(abs(v-log['sent'][:6]))))
            assert (log['sent'][6]==55)==(action['p'][6]==55)
            assert arm[-1]==log['sent'][:6]+[0.]
            submitted.append(log['sent'][:6])
            if log['m5_open_event']:
                events.append([j,log['m5_open_event'],log['pika_target_mm']])
        assert events==[[e[0],e[2],e[1]]for e in gold['writes']]
        assert usb==[(j,g)for j,n,g in events]
        dy=field(fk(np.array(submitted[7]))[0][1]-fk(np.array(start['initial'][:6]))[0][1])
        print(k,blocks,len(a),max(raw_err),max(target_err),dy,events,flush=True)
        assert max(raw_err)<1e-5 and max(target_err)<1e-5 and blocks==episode['replans']
        assert corrected==([77,253] if k==4 else [])
        fields.append(dict(blocks=blocks,n=len(a),pred_error=max(raw_err),sent_error=max(target_err),dy=dy,events=events,corrected=corrected))
    demos=[]
    for m in marks:
        if m['split']!='test':continue
        net.reset_history()
        jaws=[]; steps=0;physical=None;edges=[]
        for i in range(m['start']+7,m['stop']-8,8):
            net.rows=state[i-7:i+1].copy()
            z=net._rollout(images[i-7:i+1].copy()[None],state[i].copy(),state[i].copy())
            assert np.isfinite(z).all() and z.shape==(8,7)
            for j,g in enumerate(z[:,6]):
                net.corrector.acknowledge(g)
                net.post.close_history.append(bool(net.original[j]))
                goal=split_goal(g,physical,net.info['m6_stage'],30)
                assert (goal==55)==(g==55)
                if goal!=physical:edges.append([steps*8+j,int(goal)])
                physical=goal
                jaws.append(int(g))
            steps+=1
        assert set(jaws)=={5,55}
        cube=[at for at,goal in edges if goal==30]
        assert len(cube)==1 and m['release']<cube[0]+m['start']+7<m['second'][-1]
        assert next(goal for at,goal in edges if goal!=55)==5
        demos.append(dict(rank=m['rank'],blocks=steps,closed=jaws.count(5),edges=edges))
    assert len(demos)==8 and sum(a['n'] for a in fields)==1862
    report=dict(profile=KEY,sha256=p['sha256'],native_can_offline_verified=True,windows=demos,
                duration=p['duration'],decoded_mm=decoded,hardware_commands=0,field=fields,
                candidate=read(B/'candidate.json'),bank=sha(s.parent/p['field_m5']['bank']),gripper_transport=p['gripper_transport'],
                replan_ms_p50_p95_max=np.percentile(lat,[50,95,100]).round(2).tolist())
    write(B/sys.argv[3],report)
    print('verified',report['replan_ms_p50_p95_max'],flush=True)
if __name__=='__main__':test()
