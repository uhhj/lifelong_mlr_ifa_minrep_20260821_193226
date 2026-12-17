"""Exercise the actual console route on held-out I2 windows. No live driver or socket."""
import json,sys,struct,hashlib
from pathlib import Path
from build import KEY,B3,read,sha,D,I,params,write,PROOF
import numpy as np
import torch

from unittest.mock import patch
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

@torch.inference_mode()
def run(station):
    sys.path.insert(0,str(station))
    import runner
    import catalog
    assert catalog.HERE==station
    p=runner.PROFILES[KEY]
    assert params()==p and p['task']=='I2'
    assert not any(k in p for k in ('start_range','gripper_close_below_feedback','e03_retry15'))
    assert not catalog.outside_start([0.]*7,p)
    assert runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(KEY,p)
    assert [runner.pika_binary_goal(p,width,5.) for width in (5.,49.99,50.,55.)]==[5,5,55,55]
    decoded=packet_test(station)
    net=runner.load_policy(p)
    assert net.targets.tolist()==net.post.targets.tolist()==[55.,5.,5.,55.]
    assert net.graph and net.post.graph and net.post.fit is None
    assert net.post.close_windows==(1,8,24,48)
    print('loaded GPU',flush=True)
    sys.path.insert(0,str(I/'code'))
    import evaluate_i2 as ev
    dataset=ev.tr.Dataset('J')
    front,back,wrist=ev.load_all(dataset)
    for a,b in [(front,net.model),(back,net.post.model)]:
        assert all(torch.equal(v,b.state_dict()[key]) for key,v in a.state_dict().items())
    state=dataset.state
    stamps=np.load(I/'cache/stamps_ns.npy')
    rows=[]
    for k,m in enumerate(dataset.markers):
        if m['split']!='test':continue
        ii=np.sort(dataset.starts['test'][dataset.owner[dataset.starts['test']]==k])
        old=None
        counts=[0,0]
        changes=[]
        closes=0
        referr=0.
        metric=0.
        nsteps=0
        prev=None
        for ind in ii:
            i=int(ind)
            if prev is None or prev+1!=i:
                net.reset_history()
                hist=[]
                second=False
                offset=0
            prev=i
            gap=dataset.gap[i-7:i]
            assert not gap.any()
            seq=[(t,t)for t in range(i-7,i+1)]
            times=stamps[i-7:i+1].tolist()
            current=state[i].tolist()
            query=dict(q=current,state_rows=state[i-7:i+1].tolist(),execution=0,mode_at_query='preview')
            x=dataset.images[i-7:i+1]
            pred=net.predict_window(x.transpose(0,1,3,4,2),query,times,seq)
            trace=net.trace
            assert trace['ready'] and trace['offset']==offset and np.isfinite(pred).all()
            if offset==0:
                second=second or any(hist)
                assert trace['policy_stage']==('post' if second else 'J35')
                model=back if second else front
                ob=dataset.inputs[i].copy()
                if second:ob[:4]=ev.memory(hist)
                np.testing.assert_allclose(trace['prior_close_features'],ob[:4],atol=1e-6)
                c=ev.encode(model,x[None].copy())
                rel,y=ev.forward(model,c,torch.as_tensor(ob[None],device='cuda'))
                target=(rel[0]*model.command_scale[:6]).double().cpu().numpy()
                if not second:
                    target[:,:3]+=ev.shift(x[:,1],wrist)
                    assert len(trace['wrist_delta_mm'])==3
                xyz,R=ev.geom.compose(np.array(current[:6])[None],target)
                actual,Q=ev.geom.fk(net.chunk[:,:6].astype(float))
                err=np.linalg.norm(actual-xyz,axis=-1)
                referr=max(referr,float(err.max()))
                metric=max(metric,float(ev.geom.rotation_deg(R,Q).max()))
                assert np.isfinite(err).all()
                labels=y[0].argmax(-1).cpu().tolist()
                counts[int(second)]+=1
            expect=p['jaw_intents'][labels[offset]]
            assert expect==trace['jaw_intent'],(m['rank'],i,expect,trace['jaw_intent'])
            closed=expect in ('CLOSE','HOLD')
            hist.append(int(closed))
            if closed:closes+=1
            goal=runner.pika_binary_goal(p,pred[6],current[-1])
            assert goal==pred[6]==(5 if closed else 55)
            if goal!=old:changes.append([i-m['start'],goal])
            old=goal
            offset=(offset+1)%8
            nsteps+=1
        assert all(counts) and closes>0 and nsteps==len(ii)
        assert referr<.25 and metric<.1,(referr,metric)
        row=dict(rank=m['rank'],windows=nsteps,closed=closes,changes=changes,blocks=counts,
                 max_mm=round(referr,7),max_deg=round(metric,7))
        print(row,flush=True)
        rows.append(row)
    assert len(rows)==8 and sum(a['windows']for a in rows)==3313
    assert len(read(I/'evaluation.json')['test'])==len(rows)
    return dict(profile=KEY,backend='cuda_archive',sha256=p['sha256'],runner_sha256=sha(station/'runner.py'),
        adapter_sha256=sha(station/'i2_wrist_policy.py'),gripper_transport='Pika USB 0x17',
        intent_target_mm=[55,5,5,55],native_can_offline_verified=True,wrist_sha256=p['wrist_sha256'],
        windows=rows,decoded_mm=decoded,gripper_transition_differences=0,hardware_commands=0)
if __name__=='__main__':
    torch.set_num_threads(2)
    station=Path(sys.argv[1]).resolve()
    report=run(station)
    write(D/sys.argv[2],report)
    print('PASS',flush=True)
