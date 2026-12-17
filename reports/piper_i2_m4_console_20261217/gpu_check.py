"""Hardware-free GPU parity tests of the streaming M4 console adapter."""
import sys,json,struct,time
from pathlib import Path
from stage_m4 import B,W,KEY,OLD,PROOF,MODULE,read,write,sha
Z=W/'cube_transition_20261217/final_replay'
U=W/'release_m4_20261217/window'
sys.path[:0]=[str(U),str(Z)]
from inputs import *
from m4 import episode,fieldkeys,mix,infer,load_head
def expected(k,aux):
    data=episode(k)
    v=mix(data,infer(aux,data),np.load(U/f'front{k}.npy'),read(U/'m4_selection.json')['params'])
    return dict(ix=data['ix'],closed=v['closed'],joints=v['joints'],original=data['score']>.5,post=v['post'])
import torch
torch.set_num_threads(4)
from unittest.mock import patch
import runner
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


def evaluate():
    p=runner.PROFILES[KEY]
    assert p['gripper_transport']=='pika_usb17' and runner.uses_i1_pika_usb17(p)
    assert not runner.uses_fixed_grip(KEY,p)
    assert [runner.pika_binary_goal(p,g,5.) for g in (5,49.99,50,55)]==[5,5,55,55]
    assert runner.PROFILES[OLD]=={**{k:v for k,v in p.items() if k!='release_m4'},'duration':23,'version':runner.PROFILES[OLD]['version']}
    assert sha(W/'aligned.npz')==p['aligned_a0']['sha256']
    assert p['duration']==23
    for n,h in p['release_m4']['sha256'].items():
        assert sha(B/'weights'/n)==h
    decoded=packet_test(s)
    net=runner.load_policy(p)
    assert net.__class__.__name__=='M4Predictor'
    assert list(net.targets)==[55,5,5,55]
    print('loaded',flush=True)
    lat=[]
    records=[]
    aux=load_head()
    for k in fieldkeys:
        f=next(logs.glob('20261217_'+k+'_*'+OLD+'.jsonl'))
        t,q,old,x,c,g,a,h=calc(f)
        exp=expected(k,aux)
        net.reset_history()
        prev=None
        errs=[]
        i=-1
        for j,row in enumerate(h):
            win=row['window']
            st=[z['stamp']for z in win]
            seq=[tuple(z['cameras'][c]['sequence']for c in ['external','wrist'])for z in win]
            x=rgb(f,row).transpose(0,1,3,4,2)
            query=dict(q=row['q'],state_rows=row['plan']['state_rows'],mode_at_query='execute',execution=1,
                       previous_sent=row['plan']['previous_sent'],previous_stamp=prev)
            start=time.perf_counter()
            result=net.predict_window(x,query,st,seq)
            dt=(time.perf_counter()-start)*1000
            prev=st[-1]
            off=row['plan']['offset']
            if off==0:
                lat.append(dt)
                i+=1
                assert j==exp['ix'][i]
                ref=exp['joints'][i]
                assert net.trace['policy_stage']=='M4'
                assert np.array_equal(net.trace['m3_closed'],exp['original'][i])
                assert abs(net.trace['post_weight']-exp['post'][i])<1e-4
            assert net.trace['offset']==off and net.trace['ready']
            assert result[6]==(5 if exp['closed'][i,off] else 55),(j,result[6])
            errs.append(np.abs(np.array(result[:6])-ref[off]).max())
        print('field',k,len(h),max(errs),flush=True)
        assert max(errs)<1.e-5
        records.append(dict(steps=len(h),blocks=i+1,max_rad=float(max(errs))))
    demos=[]
    for k,m in enumerate(marks):
        if m['split']!='test':continue
        exp=expected(k,aux)
        net.reset_history()
        errors=[]
        goals=[]
        for i,j in enumerate(exp['ix']):
            net.rows=state[j-7:j+1].copy()
            x=images[j-7:j+1].copy()[None]
            anchor=state[j,:6].astype(float)
            pred=net._rollout(x,state[j].copy(),state[j].copy())
            ref=exp['joints'][i]
            errors.append(np.abs(pred[:,:6]-ref).max())
            desired=np.where(exp['closed'][i],5,55)
            assert np.array_equal(pred[:,6],desired),(k,j,pred[:,6],desired)
            goals.extend(desired.tolist())
            net.post.close_history.extend(net.original.tolist())
        print('demo',k,len(errors),max(errors),flush=True)
        assert max(errors)<1.e-5 and set(goals)=={5,55}
        demos.append(dict(rank=m['rank'],blocks=len(errors),max_rad=float(max(errors)),closed=goals.count(5)))
    assert sum(r['steps'] for r in records)==1598
    assert len(demos)==8 and sum(t['blocks']for t in demos)==411
    report=dict(profile=KEY,backend='J35/E03 M4',duration=p['duration'],auxiliary=p['release_m4']['sha256'],sha256=p['sha256'],runner_sha256=sha(s/'runner.py'),
                adapter_sha256=sha(s/MODULE),memory_sha256=sha(W/'aligned.npz'),gripper_transport='pika_usb17',
                intent_target_mm=net.targets.tolist(),native_can_offline_verified=True,windows=demos,field=records,
                decoded_mm=decoded,gripper_transition_differences=0,hardware_commands=0,
                replan_ms_p50_p95_max=np.percentile(lat,[50,95,100]).round(2).tolist())
    write(B/sys.argv[2],report)
    print('verified',report['replan_ms_p50_p95_max'])
if __name__=='__main__':
    evaluate()
