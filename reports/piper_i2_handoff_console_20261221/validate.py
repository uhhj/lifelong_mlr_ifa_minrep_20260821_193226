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
import handoff_predictor, jointview_predictor, settle_predictor, retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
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
    assert (plan['arm_model'],plan['arm_step']) in [('steady',1440),('settle_held',1560),('jointview',900),('release_bridge',1000)] and plan['retain_epoch']==15 and plan['jaw_parent_epoch']==13
    assert plan['settle_model']=='Settle-Held' and abs(sum(plan['settle_weights'])-1.)<1.e-5
    assert plan['history']==8 and plan['pick4_model']=='JointView' and plan['pick4_step']==900
    assert plan['pick4_active']==(plan['arm_model']=='jointview')
    assert plan['handoff_model']=='cal1+Move3' and plan['jaw_goal_mm']==y[6]
    if plan['arm_model']=='release_bridge':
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
from functools import lru_cache
SOURCES=[
  [
    "20261221_144059",
    "bd1547e3dba140bf37683467388a0b9f0a9ebeeaa778f5f4972b6cc40bb7b7bc",
    "292f65ffe6bcf841bf43705ef83d6e5b32bb8817536714c1b53371771d96713d",
    43,
    "b1f60199b5c150980b12ce719b66ac398230beee9440be606dfe81cf5e0fa913"
  ],
  [
    "20261221_144800",
    "964944cf9dc8c359b4e464abdc64ae0ea9fb3b165af50c47b63c757aeb28dfaf",
    "94137700ef1ff2d2a553f93f2e67c2c4a5c87d147f0677a9d66324b3cb3f784d",
    880,
    "711bbcbcb17b7aa4f3c74bcae1ee84f647288cd1dc0cf90252fe18d098822120"
  ],
  [
    "20261221_144937",
    "87abadef116600768f8994650299db1b41c51ccf530e7193740118cfbce305da",
    "681547c675059903b5c1b04ab81fc35d055f324c4277fe9c364d7be644fe56ea",
    899,
    "9b89858bf8ce5274aec1d968ea0fcc01b859dee6e2f90785bf8d9cefec51cb47"
  ],
  [
    "20261217_205040",
    "2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3",
    "c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89",
    704,
    "5cf315bef8a42748f299155f7653b50656440af7b3ef38d0a9cf966f7eaaef48"
  ]
]
def file(i):
    stamp,f,g,n=SOURCES[i][:4]
    log=next((WORK/'policy_runs').glob(stamp+'_*I2-*.jsonl'))
    inputs=log.with_suffix('')/'inputs.jsonl'
    assert digest(log)==f and digest(inputs)==g
    return log
def lines(f):return [json.loads(line)for line in f.open('rb') if line.strip()]
@lru_cache(maxsize=64)
def image(p):
    raw=cv2.imread(str(p))
    assert raw.shape==(144,384,3)
    x=np.stack(np.hsplit(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),2))
    return x
class Recorded:
    def __init__(self,i):
        self.log=log=file(i)
        self.root=log.with_suffix('')
        self.execution=lines(log)
        self.sent=a=[v for v in self.execution if v.get('sent')]
        assert len(a)==SOURCES[i][3]
        self.initial=next(v for v in self.execution if v['event']=='start')
        by={v['stamp']:v for v in lines(self.root/'inputs.jsonl') if v.get('mode_at_query')=='execute'}
        self.records=[by[x['stamp']] for x in a]
    def payload(self,j):
        row=self.records[j];w=row['window']
        frames=np.stack([image(self.root/x['images']['model'])for x in w])
        ids=[tuple(x['cameras'][name]['sequence']for name in ['external','wrist'])for x in w]
        assert len(ids)==8 and (np.diff(ids,axis=0)==1).all()
        q=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
        return frames,q,row['history'],ids


def replay(model,timing):
    result=read(BUNDLE/'result.json')
    reports=read(BUNDLE/'motion_field.json')
    assert reports['locked']==FINAL==result['weights']
    rows=[]
    for i in range(4):
        rec=Recorded(i)
        src=BUNDLE/f'motion_{i}.npz'
        expected=reports['trials'][i]
        assert digest(src)==expected['private_digest']
        gold=dict(np.load(src,allow_pickle=False))
        assert np.array_equal(gold['stamp'],[r['stamp']for r in rec.sent])
        model.reset_history()
        sess=viewer()
        images=hashlib.sha256()
        out=[];goals=[];active=[];phases=[];modes=[];owner=[]
        t0=len(timing)
        for j in range(expected['n']):
            data=rec.payload(j)
            images.update(data[0].tobytes())
            v,goal=infer(model,sess,*data,timing)
            tr=model.trace
            active.append(tr['pick4_active'])
            phases.append(int(tr['m6_stage']))
            out.append(v+[goal]);goals.append(goal)
            modes.append(tr['handoff_mode']);owner.append(tr['arm_model'])
            assert goal==gold['candidate'][j,6] and modes[-1]==gold['mode'][j] and active[-1]==gold['active'][j],(i,j,goal,modes[-1])
            assert tr['pick4_parent_goal']==[5.,30.,55.][int(gold['prior'][j])]
            assert tr['pick4_parent_stage']==int(gold['route'][j])
            assert abs(tr['handoff_span_mm']-gold['travel'][j])<.0001 and abs(tr['handoff_feedback_mm']-gold['obs'][j])<.00001
            assert np.allclose(tr['handoff_logits'] if tr['handoff_logits'] is not None else [-999.,-999.],
                               gold['score'][j],rtol=0,atol=.00002),(i,j,tr['handoff_logits'],gold['score'][j])
            assert np.max(abs(gold['candidate'][j,:6]-v))<1.e-6,(i,j)
        assert images.hexdigest()==SOURCES[i][4] and sum(active)==expected['pickup']
        a=np.asarray(out,np.float64)
        err=float(abs(a[:,:6]-gold['candidate'][:,:6]).max())
        changes=[[j,y]for j,y in enumerate(goals)if not j or y!=goals[j-1]]
        steps=lambda seq:[[j,t]for j,t in enumerate(seq) if j==0 or seq[j-1]!=t]
        assert changes==[[j,w]for j,_,w in result['field'][i]['new']]
        assert steps(modes)==[[j,u]for j,_,u in expected['mode']]
        assert steps(owner)==[[j,u]for j,_,u in expected['owner']]
        if action=='stage':
            np.savez(ROOT/f'pred_{i}.npz',targets=a,parts=phases,active=active,modes=modes)
        else:
            original=np.load(ROOT/f'pred_{i}.npz')
            for k,p in [('targets',a),('parts',phases),('active',active),('modes',modes)]:
                assert np.array_equal(original[k],p),(k,i)
        img,q,t,seq=rec.payload(0)
        for session in (0,1):
            y=model.predict_window(img,dict(q,execution=session,mode_at_query='preview' if session==0 else 'execute'),t,seq)
            assert y==out[0] and not model.transferred and model.trace['arm_model']=='steady' and not model.trace['pick4_active']
            assert model.trace['handoff_mode']=='base' and not model.router.active and not model.router.done
        rows.append(dict(trial=i+1,n=len(out),counts=[goals.count(u) for u in (5,30,55)],stage4=sum(active),
            prefix=expected['prefix'],changes=changes,modes=steps(modes),owners=steps(owner),max_error_rad=err,goal_differences=0,
            axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),phases=tensorhash(np.asarray(phases,dtype='<i8')),
            hash=SOURCES[i][1],inputs=SOURCES[i][2],images=images.hexdigest(),reference=digest(src),
            latency_ms=np.percentile(timing[t0:],[50,95,100]).round(4).tolist()))
        print('replay',i+1,len(out),sum(active),changes,err,flush=True)
    return dict(windows=rows,reset_checks=2*len(rows))
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==49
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
    assert type(model)==handoff_predictor.Handoff and model.first.name=='A23-Retain15' and model.history is model.first.history
    print('loaded',action,flush=True)
    sample=Recorded(0).payload(0)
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
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],pick4=cfg['pick4'],handoff=cfg['handoff'],peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==4 and len(timing)==2526
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
