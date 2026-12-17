"""Archive and mock dispatch only, including nine real records."""
from stage7 import *
import time,struct
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(OFF))
import flow7
from flow7 import pairedmix
from paired7 import expert
def single(net,im,qs,h,q):
    # Compare at the same batch size as live inference, including FP32 history.
    pairs=[expert(net,im[i:i+1],qs[i:i+1].astype('f').astype(float),h[i:i+1],q[i:i+1])for i in range(len(q))]
    return tuple(np.concatenate(x) for x in zip(*pairs))
from paired7 import dispatch
from common import *
from stage7 import *
import runner,torch
from i2_m6_motion import split_goal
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
    assert p['duration']==30 and runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(KEY,p)
    assert {k:v for k,v in p.items()if k!='field_m7'}==dict(runner.PROFILES[OLD],version=p['version'])
    assert [runner.pika_binary_goal(p,g,5.)for g in (5,49.99,50,55)]==[5,5,55,55]
    decoded=packet_test(s)
    net=runner.load_policy(p)
    assert net.__class__.__name__=='M7Predictor'
    import i2_m7
    print('loaded',decoded,flush=True)
    demos=[]
    for m in marks:
        if m['split']!='test':continue
        net.reset_history()
        post=0;steps=0;goals=set()
        for i in range(m['start']+7,m['stop']-8,8):
            ix=np.arange(i-7,i+1)
            query=dict(q=state[i].tolist(),state_rows=state[ix].tolist(),mode_at_query='preview',
                       execution=0,previous_sent=None,previous_stamp=None)
            with patch.object(i2_m7,'monotonic_ns',lambda:(i+1)*33333333):
                y=net.predict_window(images[ix].transpose(0,1,3,4,2),query,((ix+1)*33333333).tolist(),[(j,j)for j in ix.tolist()])
            assert len(y)==7 and np.isfinite(y).all()
            goals.add(net.trace['m7_goal_mm'])
            steps+=1
            post+=int(net.trace['m7_blend']>0)
        demos.append(dict(rank=m['rank'],windows=steps,tail=post,goals=sorted(goals)))
        print(demos[-1],flush=True)
    lat=[];fields=[]
    for k,f in enumerate(F,1):
        r,start,a,h=get(f)
        z=dict(np.load(OFF/f'field_{k}.npz'))
        u=int(z['release'])
        ref=pairedmix(z,net.m7_net,net.m7_ratio,net.m7_rate,net.m7_reference)
        t=np.array([v['predicted_ns'] for v in h])
        with patch.object(flow7,'expert',single):
            current=pairedmix(dict(z,dt=np.diff(t,prepend=t[0])*1e-9),net.m7_net,net.m7_ratio,net.m7_rate,net.m7_reference)
        gold=dispatch(z,current)
        net.reset_history()
        state0=NS(active=True,ready=lambda now:None,observation_sample=lambda now:(sample,now))
        usb=[];arm=[]
        session=runner.Session(state0,NS(command=lambda v,log:arm.append(v)),lambda row:None,0,b3_tracking=True,profile=p)
        session.started=session.last_sent=start['mono_ns']
        session.gripper=NS(move=lambda goal:usb.append((j,goal))or action['send_started_ns'])
        prev=None
        cache={};outputs=[];sent=[]
        for j,(action,row) in enumerate(zip(a,h)):
            win=row['window']
            stamps=[w['stamp'] for w in win]
            seq=[tuple(w['cameras'][cam]['sequence'] for cam in ('external','wrist'))for w in win]
            for w in win:
                if w['stamp'] not in cache:cache[w['stamp']]=rgb(f,dict(window=[w]))[0]
            x=np.stack([cache[o['stamp']]for o in win])
            session.previous=a[j-1]['sent']if j else start['initial']
            query=dict(q=row['q'],state_rows=row['plan']['state_rows'],mode_at_query='execute',execution=1,
                       previous_sent=session.previous,previous_stamp=prev)
            tick=time.perf_counter()
            with patch.object(i2_m7,'monotonic_ns',lambda:row['predicted_ns']):
                y=net.predict_window(x.transpose(0,1,3,4,2),query,stamps,seq)
            if net.trace['recomputed']:lat.append((time.perf_counter()-tick)*1000)
            assert net.trace['offset']==z['offset'][j] and net.trace['policy_stage']=='M7'
            assert net.trace['m7_post']==(j>=u) and net.trace['m7_goal_mm']==action['sent'][6],(j,u)
            assert y[6]==action['p'][6]
            outputs.append(y)
            sample=action['measured_at_send']
            prev=stamps[-1]
            now=action['mono_ns']
            session.beat=now
            session.requested=prev
            msg=dict(stamp=prev,q=row['q'],p=y,full=True,i1_plan=dict(m5_weight=net.trace['m5_weight'],m6_stage=net.trace['m6_stage']),gripper_at_image=action['gripper_at_image'])
            with patch.object(runner,'time',NS(monotonic_ns=lambda:action['send_started_ns'])):
                rowout=session.prediction(msg,now)
            assert arm[-1]==rowout['sent'][:6]+[0.]
            sent.append(rowout['sent'])
        assert usb==[(j,v['sent'][6])for j,v in enumerate(a)if v['pika_write_sent']]
        prefix=float(abs(np.array(outputs)[:u]-z['raw'][:u]).max())
        pred=float(abs(np.array(outputs)-current).max())
        dispatched=float(abs(np.array(sent)-gold).max())
        clock=float(np.rad2deg(abs(current[:,:6]-ref[:,:6]).max()))
        print(k,len(a),prefix,pred,dispatched,clock,len(usb),flush=True)
        assert max(prefix,pred,dispatched)<1e-4
        fields.append(dict(k=k,n=len(a),prefix=u,pred_error=pred,sent_error=dispatched,clock_deg=clock,
                           prefix_error=prefix,goal_mismatches=0,write_mismatches=0,writes=len(usb)))
    assert len(demos)==8 and sum(a['n'] for a in fields)==5506 and sum(a['prefix']for a in fields)==3827
    report=dict(profile=KEY,sha256=p['sha256'],native_can_offline_verified=True,windows=demos,
                duration=p['duration'],decoded_mm=decoded,hardware_commands=0,field=fields,
                candidate=read(B/'candidate.json'),gripper_transport=p['gripper_transport'],
                replan_ms_p50_p95_max=np.percentile(lat,[50,95,100]).round(2).tolist())
    write(B/'proof7.json',report)
    print('verified',report['replan_ms_p50_p95_max'],flush=True)
if __name__=='__main__':test()
