"""GPU + mock I/O. Replay all four sessions through the station methods."""
from stage_m5 import *
import time,struct
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(U))
from inputs import *
import runner,torch
import runpy
coordinated=runpy.run_path(str(U/'motion.py'))['coordinated']
from correction import Correction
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
        for goal in [55,5,55]:link.request(dict(op='move',width_mm=goal))
    assert frames==[usb.POSITION[k]for k in (55,5,55)]
    decoded=[]
    for packet in frames:
        cmd,rad,tail=struct.unpack('<Bf2s',packet)
        assert cmd==0x17 and tail==b'\r\n'
        decoded.append(round(width(rad),5))
    assert all(abs(x-y)<.021 for x,y in zip(decoded,[55,5,55]))
    return decoded



def test():
    p=runner.PROFILES[KEY]
    assert p['duration']==23 and runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(KEY,p)
    assert {k:v for k,v in p.items()if k!='field_m5'}==dict(runner.PROFILES[OLD],version=p['version'])
    assert sha(B/'bank.npz')==p['field_m5']['sha256']
    assert [runner.pika_binary_goal(p,g,5.)for g in (5,49.99,50,55)]==[5,5,55,55]
    assert runner.Session(None,None,None,0,profile=runner.PROFILES[OLD]).m5_open is None
    decoded=packet_test(s)
    bank=dict(np.load(B/'bank.npz'))
    net=runner.load_policy(p)
    assert net.__class__.__name__=='M5Predictor'
    print('loaded',flush=True)
    lat=[]
    fields=[]
    for k,f in enumerate(files,1):
        gold=read(U/'continuous.json')[k-1]['M5']
        r,start,a,h=get(f)
        cache=dict(np.load(U/f'run{k}.npz'))
        state0=NS(active=True,ready=lambda now:None,observation_sample=lambda now:(sample,now))
        usb=[]; arm=[]
        session=runner.Session(state0,NS(command=lambda v,log:arm.append(v)),lambda row:None,0,b3_tracking=True,profile=p)
        session.started=session.last_sent=start['mono_ns']
        session.previous=start['initial']
        session.gripper=NS(move=lambda goal:usb.append((j,goal))or action['send_started_ns'])
        prev=None
        net.reset_history()
        independent=Correction(bank,cache['q'][0],rgb(f,h[0]))
        last=start['initial']
        target_err=[]; raw_err=[]; submitted=[]
        events=[]
        blocks=0
        for j,(action,row) in enumerate(zip(a,h)):
            win=row['window']
            stamps=[z['stamp']for z in win]
            seq=[tuple(z['cameras'][cam]['sequence']for cam in ('external','wrist'))for z in win]
            x=rgb(f,row)
            i=row['plan']['offset']
            query=dict(q=row['q'],state_rows=row['plan']['state_rows'],mode_at_query='execute',execution=1,
                       previous_sent=session.previous,previous_stamp=prev)
            tick=time.perf_counter()
            y=net.predict_window(x.transpose(0,1,3,4,2),query,stamps,seq)
            ms=(time.perf_counter()-tick)*1000
            assert net.trace['offset']==i and net.trace['policy_stage']=='M5'
            if i==0:
                lat.append(ms)
                z=cache['starts']
                end=z[blocks+1] if blocks+1<len(z)else len(a)
                ref=independent.plan(cache['q'][j],cache['p'][j:end],cache['wrist'][blocks],cache['kind'][blocks],cache['phase'][blocks])
                initial=j
                blocks+=1
            base=ref[j-initial]
            independent.acknowledge(base[6])
            raw_err.append(float(np.max(abs(base-y))))
            assert y[6]==action['p'][6]
            sample=action['measured_at_send']
            prev=stamps[-1]
            now=action['mono_ns']
            session.beat=now
            session.requested=prev
            msg=dict(stamp=prev,q=row['q'],p=y,full=True,i1_plan=dict(m5_weight=net.trace['m5_weight']),gripper_at_image=action['gripper_at_image'])
            with patch.object(runner,'time',NS(monotonic_ns=lambda:action['send_started_ns'])):
                log=session.prediction(msg,now)
            v=coordinated(base,sample,last,cache['dt'][j],'coord',independent.urgency)
            last=np.r_[v,base[6]]
            target_err.append(float(np.max(abs(last-log['sent']))))
            assert arm[-1]==log['sent'][:6]+[0.]
            submitted.append(log['sent'][:6])
            if log['m5_open_event']:
                events.append([j,log['m5_open_event'],log['pika_target_mm']])
        assert events==[[e[0],e[2],e[3]]for e in gold['events']]
        assert usb==[(j,g)for j,n,g in events]
        dy=field(fk(np.array(submitted[7]))[0][1]-cache['x'][0,1])
        print(k,blocks,len(a),max(raw_err),max(target_err),dy,events,flush=True)
        assert max(raw_err)<1e-5 and max(target_err)<1e-5 and dy==gold['dy']
        fields.append(dict(blocks=blocks,n=len(a),pred_error=max(raw_err),sent_error=max(target_err),dy=dy,events=events))
    demos=[]
    for m in marks:
        if m['split']!='test':continue
        net.reset_history()
        jaws=[]; steps=0
        for i in range(m['start']+7,m['stop']-8,8):
            net.rows=state[i-7:i+1].copy()
            z=net._rollout(images[i-7:i+1].copy()[None],state[i].copy(),state[i].copy())
            assert np.isfinite(z).all() and z.shape==(8,7)
            for j,g in enumerate(z[:,6]):
                net.corrector.acknowledge(g)
                net.post.close_history.append(bool(net.original[j]))
                jaws.append(int(g))
            steps+=1
        assert set(jaws)=={5,55}
        demos.append(dict(rank=m['rank'],blocks=steps,closed=jaws.count(5)))
    assert len(demos)==8 and sum(a['n'] for a in fields)==2006
    report=dict(profile=KEY,sha256=p['sha256'],native_can_offline_verified=True,windows=demos,
                duration=p['duration'],decoded_mm=decoded,hardware_commands=0,field=fields,
                candidate=read(B/'candidate.json'),bank=sha(B/'bank.npz'),gripper_transport=p['gripper_transport'],
                replan_ms_p50_p95_max=np.percentile(lat,[50,95,100]).round(2).tolist())
    write(B/sys.argv[2],report)
    print('verified',report['replan_ms_p50_p95_max'],flush=True)
if __name__=='__main__':test()
