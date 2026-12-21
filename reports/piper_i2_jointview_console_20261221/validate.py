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
import jointview_predictor, settle_predictor, retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule,sustain_predictor,retain_predictor,settle_predictor,jointview_predictor))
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
    assert (plan['arm_model'],plan['arm_step']) in [('steady',1440),('settle_held',1560),('jointview',900)] and plan['retain_epoch']==15 and plan['jaw_parent_epoch']==13
    assert plan['settle_model']=='Settle-Held' and abs(sum(plan['settle_weights'])-1.)<1.e-5
    assert plan['history']==8 and plan['pick4_model']=='JointView' and plan['pick4_step']==900
    assert plan['pick4_active']==(plan['arm_model']=='jointview')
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
    assert info['plan']['arm_step']==1440 and info['plan']['arm_model']=='steady'
    assert info['plan']['policy_stage']=='MLR+IFA I2 A23-Retain15'
    goal=judge(viewer(),packets[-1])
    model.reset_history()
    return dict(cameras=2,frames=8,short_histories=7,message_goal=goal)
from functools import lru_cache
SOURCES=[
 [
  "20261221_125006",
  "7fb3044da7ae28079a8287997917102edf65b50ca873067e2456f56dbfe57029",
  "58356a5c6a05e18e6166c512ceff2b34b37273b305b6aeadb80ee4cf9529cb41",
  598,
  "2782accc7c7e4cb14bbcb2ac0cb0c8e4fe09a2b318b56f9adeb3d5a562467a5f"
 ],
 [
  "20261221_125412",
  "595890eef1fa247ff8f2c2e322eb8144f4b68f87196e9baf102fc65a36ad8eb9",
  "aed5654f0a887c23ff3e0d3a3a3df3624106d759b11695468469d78568406c91",
  843,
  "55e5274170d8df29609993e7096a36edbb7275bd3715dcde91d7a427cb703398"
 ],
 [
  "20261221_125531",
  "820bd90264a268f36ff9ffdbc1d4ec1262c4d45d63fa5de40dcbf1ac77540175",
  "84342b56ea07d5e87fa935359c2fcaeb67110b04f9c3b293f2eed286bff4ce4c",
  658,
  "6d0cb32f8e6b090c0f07e399ec7d2b08dfacb6ca54cdfd659503779bea2e3c0d"
 ],
 [
  "20261221_125656",
  "e05e8ec04f8ba593e484f6d27bb7814b2209087cc0d5bdf21a09f509f406781d",
  "fdf0eedcbf601ee1f711c57eca307b2e0ec9b0e4a2767cbd2c876e5ae7f103fb",
  395,
  "38a1b38a1b1e008f0947a48ad88a18bc15eb7e242081cd56fa7d8ba9ec5ae5db"
 ],
 [
  "20261221_125826",
  "6dbf3c4d711455bc151e3281e82d5dde44557e720f51c2e0404d410a31b225c0",
  "db18538fce33ec0a70ef8084939108befa7ae21447b829e8d1609edc4d634cb9",
  876,
  "d8d92e609c8c915fe405fb8029547c1a751ba96dc3ea5a143d750204dbeba39c"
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
    refs=read(BUNDLE/'paired4.json')['records']
    export=read(BUNDLE/'export4.json')['checks']
    rows=[]
    for i in (range(6) if action=='stage' else [5]):
        rec=Recorded(i)
        src=BUNDLE/f'fourth_{i}.pt'
        db=torch.load(src,map_location='cpu',weights_only=True)
        w=np.asarray([5.,30.,55.])[db['code'].numpy().reshape(-1)]
        b=torch.load(BUNDLE/f'record{i}.pt',map_location='cpu',weights_only=True)
        assert len(rec.sent)==len(w)
        model.reset_history();sess=viewer()
        images=hashlib.sha256();out=[];goals=[];active=[];phases=[];t0=len(timing)
        for j in range(len(w)):
            data=rec.payload(j)
            images.update(data[0].tobytes())
            v,goal=infer(model,sess,*data,timing)
            tr=model.trace
            active.append(tr['pick4_active'])
            phases.append(int(tr['m6_stage']))
            out.append(v+[goal]);goals.append(goal)
            assert goal==w[j],(i,j,goal,w[j])
            assert tr['pick4_parent_goal']==[5.,30.,55.][int(b['code'][j])]
            assert tr['pick4_parent_stage']==int(b['route'][j])
            if not active[-1]:
                assert np.array_equal(v,b['axes'][j].numpy()) and goal==tr['pick4_parent_goal'],(i,j)
            else:
                assert np.array_equal(tr['pick4_parent_target'],b['axes'][j].numpy()),(i,j)
                assert np.array_equal(tr['pick4_top'],b['top'][j].numpy()) and np.array_equal(tr['pick4_wrist'],b['hand'][j,:6].numpy())
            assert np.max(abs(db['axes'][j].numpy()-v))<1.e-6,(i,j)
        assert images.hexdigest()==SOURCES[i][4] and sum(active)==export[i]['stage4']
        a=np.asarray(out,np.float64)
        err=float(abs(a[:,:6]-db['axes'].numpy()).max())
        changes=[[j,y]for j,y in enumerate(goals)if not j or y!=goals[j-1]]
        assert changes==refs[i]['fourth']['events']
        if action=='stage':
            np.savez(ROOT/f'pred_{i}.npz',targets=a,parts=phases,active=active)
        else:
            original=np.load(ROOT/f'pred_{i}.npz')
            assert all(np.array_equal(original[k],v) for k,v in [('targets',a),('parts',phases),('active',active)])
        img,q,t,seq=rec.payload(0)
        for session in (0,1):
            y=model.predict_window(img,dict(q,execution=session,mode_at_query='preview' if session==0 else 'execute'),t,seq)
            assert y==out[0] and not model.transferred and model.trace['arm_model']=='steady' and not model.trace['pick4_active']
        rows.append(dict(trial=i+1,n=len(out),counts=[goals.count(u) for u in (5,30,55)],stage4=sum(active),
            parent_exact=len(w)-sum(active),changes=changes,max_error_rad=err,goal_differences=0,
            axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),phases=tensorhash(np.asarray(phases,dtype='<i8')),
            hash=SOURCES[i][1],inputs=SOURCES[i][2],images=images.hexdigest(),reference=digest(src),
            latency_ms=np.percentile(timing[t0:],[50,95,100]).round(4).tolist()))
        print('replay',i+1,len(out),sum(active),changes,err,flush=True)
    return dict(windows=rows,reset_checks=2*len(rows))
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==48
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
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
    assert type(model)==jointview_predictor.JointView and model.first.name=='A23-Retain15' and model.history is model.first.history
    print('loaded',action,flush=True)
    sample=Recorded(0).payload(0)
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    timing=[]
    with torch.jit.optimized_execution(False):
        result=replay(model,timing)
    assert all_hash(s)==before
    payload=dict(profile=ID,phase=action,head='A23-Retain',jaw_epoch=15,parent_jaw_epoch=13,epoch=15,step=1560,
        transition=cfg['settle_transition'],held=cfg['settle_held'],approach=cfg['approach'],residual=cfg['retain_step'],manifest=MANIFEST,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],pick4=cfg["pick4"],peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==6 and len(timing)==4074
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
