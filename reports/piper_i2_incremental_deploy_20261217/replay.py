"""Full I2 validation replay on the staged console. No device is opened."""
from stage import *
import time,struct
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np,torch
s=Path(sys.argv[1])
sys.path.insert(0,str(s))
import runner
from i2_m6_motion import split_goal
from catalog import outside_start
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

def dispatch_test(p,model):
    y=[.10,.55,-.63,.08,1.15,.1,55.]
    state=NS(active=True,ready=lambda now:None,observation_sample=lambda now:(y,now))
    arm=[];usb=[]
    sess=runner.Session(state,NS(command=lambda a,log:arm.append(a)),lambda a:None,0,b3_tracking=True,profile=p)
    assert sess.i1_pika_usb17 and sess.m6 and sess.m5_open is not None
    sess.previous=y.copy()
    sess.started=sess.last_sent=1000000000
    sess.gripper=NS(move=lambda goal:usb.append(goal) or now)
    for j,(stage,width)in enumerate([(0,50.),(0,49.99),(4,42.),(3,50.),(4,49.9),(7,17.),(7,50.)]):
        now=sess.last_sent+33333333
        sess.beat=sess.requested=now
        msg=dict(stamp=now,q=y,p=y[:6]+[width],full=True,i1_plan=dict(m5_weight=0.,m6_stage=stage),
            gripper_at_image=dict(stamp_ns=now,width_mm=55.,current_ma=0,status=0))
        with patch.object(runner,'time',NS(monotonic_ns=lambda:now)):
            log=sess.prediction(msg,now)
        assert np.allclose(arm[-1],y[:6]+[0.]) and log['sent'][6]==[55,5,5,55,30,30,55][j]
    assert usb==[55,5,55,30,55]
    sess.predicted=sess.beat=sess.started+30000000000
    sess.watchdog(sess.beat-1)
    try:sess.watchdog(sess.beat)
    except RuntimeError as e:assert '30.0' in str(e)
    else:raise AssertionError('duration')
    return usb

@torch.inference_mode()
def run(epoch):
    key=KEYS[epoch]
    p=runner.PROFILES[key]
    assert runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(key,p)
    assert p['duration']==30 and p['gripper_close_mm']==5 and p['gripper_open_mm']==55 and p['field_m6']['cube_mm']==30
    assert not outside_start([0.]*7,p)
    mock=dispatch_test(p,None)
    packet=packet_test(s)
    print('mock ok',mock,packet,flush=True)
    model=runner.load_policy(p)
    print('loaded',key,flush=True)
    sys.path.insert(1,str(INC))
    from adapt import Decoder
    ref=Decoder()
    ck=torch.load(s.parent/p['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    ref.load_state_dict(ck['decoder'],strict=True)
    ref=ref.cuda().eval()
    assert all(torch.equal(v,model.core.net.temporal_transformer.state_dict()[k]) for k,v in ref.temporal_transformer.state_dict().items())
    assert all(torch.equal(v,model.core.net.policy_head.head.state_dict()[k]) for k,v in ref.policy_head.state_dict().items())
    a=INC/'I2_val.pt'
    assert sha(a)==read(INC/'export.json')['I2_val']['sha256']
    frozen=torch.load(a,weights_only=True,map_location='cpu',mmap=True)
    points=[];components=[];margins=[]
    for ix in frozen['index'].split(128):
        mu,sd,logits=ref(frozen['feature'][ix].cuda())[1]
        components.extend(logits.argmax(1).tolist())
        margins.extend(torch.diff(logits.topk(2).values,dim=1).abs().flatten().tolist())
        points.append(mu[torch.arange(len(ix),device='cuda'),logits.argmax(1)].cpu().numpy())
    points=np.vstack(points)
    cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    z=np.load(INC/'windows.npz')
    windows=z['I2_val']
    meta=read(cache/'metadata.json')
    q=np.vstack([np.load(cache/'state.npy'),z['I2_extra']])
    cmd=np.load(cache/'command.npy')
    valid=np.load(cache/'gripper_valid.npy')
    rgb=np.load(cache/'images.npy',mmap_mode='r')
    pref=np.load(cache/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    n=len(rgb)
    ns=np.load(cache/'stamps_ns.npy')
    stats=[];out=[];lat=[];chosen=[]
    for ep in meta['episodes']:
        if ep['split']!='val':continue
        model.reset_history()
        state=NS(active=False)
        sess=runner.Session(state,None,lambda a:None,0,b3_tracking=True,profile=p)
        ids=np.flatnonzero((windows[:,-1]>=ep['start'])&(windows[:,-1]<ep['stop']))
        last=None;goals=[]
        assert ids[0]==len(out)
        for ii in ids:
            w=windows[ii]
            j=int(w[-1])
            frames=rgb[w] if w[0]<n else np.concatenate([pref[w[:-1]-n],rgb[j:j+1]])
            stamps=ns[w].tolist() if w[0]<n else (ns[j]+np.arange(-7,1)*33333333).tolist()
            stamps=[int(t)for t in stamps]
            obs=q[w]
            query=dict(q=obs[-1].tolist(),state_rows=obs.tolist(),execution=0,mode_at_query='preview')
            seq=[(i,i)for i in range(j-7,j+1)]
            tick=time.perf_counter()
            pred=model.predict_window(frames.transpose(0,1,3,4,2),query,stamps,seq)
            lat.append(1000*(time.perf_counter()-tick))
            tr=model.trace
            assert tr['incremental_epoch']==epoch and tr['ready'] and not tr['missing_state_indices'] and tr['m5_weight']==0
            assert len(pred)==7 and np.isfinite(pred).all()
            out.append(pred)
            chosen.append(tr["component"])
            sess.requested=stamps[-1]
            msg=dict(stamp=stamps[-1],q=query['q'],p=pred,full=True,i1_plan=dict(m6_stage=tr['m6_stage'],m5_weight=0.))
            row=sess.prediction(msg,stamps[-1]+1000000)
            last=split_goal(5 if pred[6]<50 else 55,last,tr['m6_stage'],30)
            assert row['pika_target_mm']==last and not row.get('sent') and not row.get('pika_write_sent')
            goals.append(last)
        stats.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[goals.count(k) for k in (5,30,55)]))
        print(epoch,stats[-1],flush=True)
    assert len(stats)==8 and len(out)==len(points)==3408
    j=windows[:,-1];out=np.array(out)
    units=model.core.units
    expected=q[j]+points*units
    diff=abs(out-expected)
    arms=np.rad2deg(diff[:,:6])
    err=np.abs(np.rad2deg(out[:,:6]-cmd[j,:6]))
    v=valid[j]
    agree=((out[v,6]<50)==(cmd[j[v],6]<50)).mean()
    audit=read(INC/'final_audit.json')['check']['epoch100' if epoch==100 else 'lowest_i2_val']['val']['I2']
    cmp=dict(arm_max_deg=float(arms.max()),arm_mean_deg=float(arms.mean()),width_max_mm=float(diff[:,6].max()),
             binary_differences=int(((out[:,6]<50)!=(expected[:,6]<50)).sum()),
             mae=float(err.mean()),jaw_agree=float(agree),audit_mae=audit['mae'],audit_agree=audit['jaw_agree'])
    cmp['mode_changes']=[dict(index=int(i),cached=components[i],online=chosen[i],cached_margin=margins[i],
        arm=float(arms[i].max()),widths=[float(out[i,6]),float(expected[i,6])])
        for i in np.flatnonzero(np.array(chosen)!=components)]
    cmp['jaw_changes']=[dict(index=int(i),widths=[float(out[i,6]),float(expected[i,6])])
        for i in np.flatnonzero((out[:,6]<50)!=(expected[:,6]<50))]
    print('complete',cmp,flush=True)
    report=dict(profile=key,epoch=epoch,sha256=sha(s.parent/p['checkpoint']),native_can_offline_verified=True,
        duration=p['duration'],windows=stats,n=len(j),hardware_commands=0,dispatch_mm=mock,decoded_mm=packet,
        compare=cmp,latency_ms=np.percentile(lat,[50,95,100]).round(2).tolist(),staged=read(B/'staged.json'))
    write(B/proof(key),report)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.5)
    run(int(sys.argv[2]))
