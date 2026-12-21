"""GPU preview against recorded input only. Both the USB and arm endpoints are memory sinks."""
from stage import *
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import time,io
import numpy as np, cv2, torch
s=Path(sys.argv[1]).resolve()
action=sys.argv[2]
sys.path[:0]=[str(s),str(BASE)]
import quiet_predictor, handoff_predictor, jointview_predictor, settle_predictor, retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule,sustain_predictor,retain_predictor,settle_predictor,jointview_predictor,handoff_predictor))
assert digest(BASE/'mock_run.py')==read(BASE/'verified.json')['sources']['mock_run.py']
assert action in ('stage','installed')
cfg=runner.PROFILES[ID]
ref=read(BASE/'endtoend_A23.json')
def tensorhash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def viewer():
    return runner.Session(NS(active=False),None,lambda row:None,0,b3_tracking=True,profile=cfg)
def judge(sess,msg):
    sess.requested=msg['stamp']
    row=sess.prediction(msg,msg['stamp']+1_000_000)
    assert row['mode']=='preview' and not row.get('sent') and not row.get('pika_write_sent')
    assert row['pika_target_mm']==msg['p'][6] and row['pika_target_mm'] in (5,30,55)
    return int(row['pika_target_mm'])
def infer(model,sess,frames,q,ts,seq,timing):
    t=time.perf_counter_ns()
    y=model.predict_window(frames,q,ts,seq)
    timing.append((time.perf_counter_ns()-t)/1.e6)
    plan=model.trace
    assert plan['ready'] and plan['incremental_epoch']==15 and plan['m5_weight']==0.
    assert (plan['arm_model'],plan['arm_step']) in [('steady',1440),('settle_held',1560),('jointview',900),('release_bridge',1000),('quiet',2100)] and plan['retain_epoch']==15 and plan['jaw_parent_epoch']==13
    assert plan['settle_model']=='Settle-Held' and abs(sum(plan['settle_weights'])-1.)<1.e-5
    assert plan['history']==8 and plan['pick4_model']=='JointView' and plan['pick4_step']==900
    if plan['arm_model']!='quiet':assert plan['pick4_active']==(plan['arm_model']=='jointview')
    assert plan['handoff_model']=='cal1+Move3' and plan['jaw_goal_mm']==y[6]
    assert plan['quiet_step']==2100
    if plan['arm_model']=='quiet':assert plan['quiet_prob'] is not None
    elif plan['arm_model']=='release_bridge':
        assert plan['policy_stage']=='MLR+IFA I2 cal1 + Move3'
        assert plan['handoff_mode'] in ('release','opening') and y[6]==55.
    else:
        assert plan['policy_stage']==('MLR+IFA I2 JointView 900' if plan['pick4_active'] else 'MLR+IFA I2 A23-Retain15')
    assert not plan['missing_state_indices'] and np.isfinite(y).all()
    msg=dict(stamp=ts[-1],q=q['q'],p=y,full=True,i1_plan=dict(m6_stage=plan['m6_stage'],m5_weight=0.))
    goal=judge(sess,msg)
    return y[:6],goal
class Complete(Exception):pass
def transport(model,example):
    pixels,q,h,seq=example
    for j in range(1,8):
        a=dict(q,state_rows=q['state_rows'][:j])
        assert model.predict_window(pixels[:j],a,h[:j],seq[:j])==q['q'] and not model.trace['ready']
    model.reset_history()
    cams=[]
    before=time.monotonic_ns()
    stamps=(before+np.arange(-7,1)*33333333).tolist()
    for i in range(2):
        frames=[dict(sequence=j+1,image=cv2.resize(pixels[j,i,:,:,::-1],(640,480)),
                     host_monotonic_ns=stamps[j],read_started_monotonic_ns=stamps[j])for j in range(8)]
        cams.append(NS(frames=lambda frames=frames:frames))
    reply=dict(q,execution=0,state_feedback_ns=stamps,feedback_ns=stamps[-1],mode_at_query='preview')
    packets=[]
    def receive_mock(link,msg):
        packets.append(json.loads(json.dumps(msg,allow_nan=False)))
        if msg['op']=='predict':raise Complete
        assert msg['op']=='query' and msg['window_stamps']==stamps
    stream=io.StringIO()
    with ThreadPoolExecutor(1) as pool:
        out=i1_schedule.WindowArchive(NS(root=None,index=stream,writer=pool))
        try:
            with patch.object(i1_schedule,'_store',return_value={}),patch.object(runner,'send',receive_mock),patch.object(runner,'receive',return_value=reply):
                runner.infer_loop(None,cams,model,out,i1_native=True)
        except Complete:pass
        finally:out.close()
    info=json.loads(stream.getvalue())
    assert len(packets)==2 and packets[-1]['full'] and info['history']==stamps
    assert packets[-1]['i1_plan']['m6_stage']==info['plan']['m6_stage']
    assert info['plan']['handoff_model']=='cal1+Move3' and info['plan']['handoff_mode']=='base'
    assert info['plan']['arm_step']==1440 and info['plan']['arm_model']=='steady'
    assert info['plan']['policy_stage']=='MLR+IFA I2 A23-Retain15'
    goal=judge(viewer(),packets[-1])
    model.reset_history()
    return dict(cameras=2,frames=8,short_histories=7,message_goal=goal)

def file(i):
    from observed5 import keys
    p,=(WORK/'policy_runs').glob(keys[i]+'_*I2-*.jsonl')
    return p
def replay(model,timing):
    from release5 import scanlog,cached,blended,field_data,restore,cumulative
    rows=[]
    for i in range(3):
        b=cached(i)
        gold=blended(b,field_data(b),restore())['smoothed']
        assert tensorhash(gold)==read(PLACE/'release_forward.json')['records'][i]['vector']
        model.reset_history()
        out=[];parts=[];active=[];classes=[];sess=viewer()
        for j,(_,args,r,_)in enumerate(scanlog(i)):
            if j==0:first=args
            v,w=infer(model,sess,*args,timing)
            tr=model.trace
            out.append([*v,w]);parts.append(int(tr['m6_stage']))
            active.append(tr['pick4_active']);classes.append(tr.get('quiet_class',-1))
            assert np.max(abs(gold[j]-out[-1]))<1.e-6,(i,j,out[-1],gold[j])
            if j%350==0:print(i,j,flush=True)
        a=np.asarray(out)
        assert np.array_equal(a[:,6],gold[:,6])
        old,ok=cumulative(b,gold);new,q=cumulative(b,a)
        assert q==ok and q['ok'] and np.max(abs(old-new))<1.e-6
        for _ in range(2):
            model.reset_history()
            assert model.predict_window(*first)==out[0] and not model.place.active and model.place.prob is None
        ix=[0]+(np.flatnonzero(np.diff(a[:,6]))+1).tolist()
        changes=[[j,int(a[j,6])]for j in ix]
        p=ROOT/f'pred_{i}.npz'
        if action=='stage':np.savez(p,targets=a,parts=parts,reference=gold)
        else:assert np.allclose(np.load(p)['targets'],a,rtol=0,atol=1.e-6)
        rows.append(dict(n=len(out),stage4=sum(map(int,active)),stage5=classes.count(-1)*-1+len(out),
             axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),phases=tensorhash(np.array(parts,dtype='<i8')),
             changes=changes,max_error_rad=float(abs(gold-a).max()),native=float(abs(old-new).max())))
        print('match',rows[-1],flush=True)
    return dict(windows=rows,reset_checks=6)
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==50
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.40)
    cp=torch.load(WORK/cfg['checkpoint'],map_location='cpu',mmap=True,weights_only=True)
    meta=cp['specialization']
    assert meta['name']=='sustain' and meta['updates']==1560 and meta['base']==PARENT and meta['jaw']==HEAD
    assert meta['mode']=='arm12' and meta['axis']=='aligned' and meta['sensor']['matrix'].shape==(111,512)
    assert meta['adapter']==read(TRAIN/'sustain_bundle.json')['adapter']
    best=torch.load(TRAIN/'sustain_best.pt',map_location='cpu',mmap=True,weights_only=True)
    assert best['step']==1560 and len(best['model'])==12
    assert all(torch.equal(cp['decoder']['policy_head.'+k],v)for k,v in best['model'].items())
    before=all_hash(s)
    assert before[REG]==read(ROOT/'stage.json')['registry']
    model=runner.load_policy(cfg)
    assert model.router.natural is True
    assert type(model)==quiet_predictor.Quiet and model.first.name=='A23-Retain15' and model.history is model.first.history
    print('loaded',action,flush=True)
    sys.path.insert(0,str(PLACE))
    from release5 import scanlog
    sample=next(scanlog(0))[1]
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    timing=[]
    result=replay(model,timing)
    assert all_hash(s)==before
    payload=dict(profile=ID,phase=action,head='A23-Retain',jaw_epoch=15,parent_jaw_epoch=13,epoch=15,step=1560,
        transition=cfg['settle_transition'],held=cfg['settle_held'],approach=cfg['approach'],residual=cfg['retain_step'],manifest=MANIFEST,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],pick4=cfg['pick4'],handoff=cfg['handoff'],quiet=cfg['quiet'],peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==3 and len(timing)==2228
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
