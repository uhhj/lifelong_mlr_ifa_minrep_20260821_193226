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
import sync_predictor, quiet_predictor, handoff_predictor, jointview_predictor, settle_predictor, retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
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
    assert info['plan']['sync']
    goal=judge(viewer(),packets[-1])
    model.reset_history()
    return dict(cameras=2,frames=8,short_histories=7,message_goal=goal)

def replay(model,timing):
    sys.path.insert(0,str(SYNC))
    from archive41 import rows,data,priv
    windows=[]
    for i in ([1,8,6,9] if action=='stage' else [1,8]):
        model.reset_history()
        target=data('sync%d'%i)['pred']
        motor=read(priv(i).with_suffix('')/'pika_motor_history.json')['rows']
        sess=viewer()
        out=[];fixes=0;changes=[];reconciled=0
        for j,r,pl,(pix,q,h,seq),alt,fix,t,mh in rows(i):
            meta=pl['state_feedback_ns']
            q.update(state_feedback_ns=meta,sync_motor=[v for v in motor if meta[0]['gripper_ns']-100000000<v[0]<=meta[-1]['gripper_ns']])
            begin=time.perf_counter()
            y=model.predict_window(pix,q,h,seq)
            timing.append((time.perf_counter()-begin)*1000)
            tr=model.trace
            assert tr['ready'] and tr['sync'] and tr['sync_repairs']==len(fix)
            assert tr['jaw_goal_mm']==y[6] and np.isfinite(y).all()
            fixes+=len(fix);reconciled+=int(tr['sync_reconciled'])
            g=judge(sess,dict(stamp=h[-1],q=q['q'],p=y,full=True,i1_plan=dict(m6_stage=tr['m6_stage'],m5_weight=0.)))
            if not changes or g!=changes[-1][1]:changes.append([j,g])
            out.append(y)
            assert np.max(np.abs(target[j]-y))<2e-6,(i,j,np.max(np.abs(target[j]-y)))
        assert len(out)==len(target)
        windows.append(dict(i=i,n=len(out),max_error=float(np.max(np.abs(target-out))),changes=changes,
                            repairs=fixes,reconciled=reconciled,sha=tensorhash(out)))
        print(windows[-1],flush=True)
    return dict(windows=windows,sync=cfg['sync'])
def test():
    assert cfg==check_base(s) and check_entry(s)==51
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.18)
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
    assert type(model)==sync_predictor.Sync and model.first.name=='A23-Retain15' and model.history is model.first.history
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
        assert len(result['windows'])==4
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
