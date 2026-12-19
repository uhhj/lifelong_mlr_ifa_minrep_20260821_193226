"""GPU preview against recorded input only. Both the USB and arm endpoints are memory sinks."""
from stage_a23 import *
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import time,io
import numpy as np, cv2, torch
s=Path(sys.argv[1]).resolve()
action=sys.argv[2]
sys.path[:0]=[str(s),str(BASE)]
import runner, ready_predictor, i1_schedule
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule))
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
    assert plan['history']==8 and plan['policy_stage']=='MLR+IFA I2 A23'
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
    assert info['plan']['policy_stage']=='MLR+IFA I2 A23'
    goal=judge(viewer(),packets[-1])
    model.reset_history()
    return dict(cameras=2,frames=8,short_histories=7,message_goal=goal)
def validation(model,timing):
    inc=ROOT.parent/'incremental_i2_original_20261217'
    cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    z=np.load(inc/'windows.npz')
    w=z['I2_val']
    assert tensorhash(w)==read(BASE/'preview_oracle.json')['index']
    q=np.vstack([np.load(cache/'state.npy'),z['I2_extra']])
    rgb=np.load(cache/'images.npy',mmap_mode='r')
    prefix=np.load(cache/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    stamps=np.load(cache/'stamps_ns.npy')
    meta=read(cache/'metadata.json')
    n=len(rgb);goals=[];results=[]
    proof=read(s/ADD[1])
    for ep in meta['episodes']:
        if ep['split']!='val':continue
        model.reset_history();sess=viewer()
        ids=np.flatnonzero((w[:,-1]>=ep['start'])&(w[:,-1]<ep['stop']))
        assert ids[0]==len(goals)
        widths=[]
        for j in ids:
            row=w[j]; t=int(row[-1])
            im=rgb[row] if row[0]<n else np.concatenate([prefix[row[:-1]-n],rgb[t:t+1]])
            ts=stamps[row] if row[0]<n else stamps[t]+np.arange(-7,1)*33333333
            seq=[(a,a)for a in range(t-7,t+1)]
            states=q[row].tolist()
            req=dict(q=states[-1],state_rows=states,execution=0,mode_at_query='preview')
            _,goal=infer(model,sess,im.transpose(0,1,3,4,2),req,list(map(int,ts)),seq,timing)
            widths.append(goal)
        goals+=widths
        results.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[widths.count(t)for t in (5,30,55)]))
        print('validation',len(results),len(goals),flush=True)
    assert results==proof['windows'] and len(goals)==3408
    fingerprint=tensorhash(np.asarray(goals,dtype='<i8'))
    assert fingerprint==proof['compare']['intent_hash']
    return dict(windows=results,targets=fingerprint)
def archives(model,paths,timing):
    assert len(paths)==8
    results=[];totals=[0,0,0]
    for i,path in enumerate(paths):
        model.reset_history();sess=viewer()
        q=read(BASE/'trials.json')['records'][i]
        assert digest(path)==q['capture_hash'] and digest(path.with_suffix('')/'inputs.jsonl')==q['input_hash']
        samples,get=loadcase(path)
        points=[];goals=[]
        for j in range(len(samples)):
            pix,req,ts,seq=get(j,0)
            assert len(ts)==8 and ts[-1]==samples[j]['stamp']
            arm,gap=infer(model,sess,pix,req,ts,seq,timing)
            points.append(arm);goals.append(gap)
        check=ref['measurements'][i]
        axes=tensorhash(np.array(points))
        jaw=tensorhash(np.asarray(goals,dtype='<i8'))
        assert axes==check['arm_hash']==q['arm'] and jaw==check['intents']
        cnt=[goals.count(t)for t in (5,30,55)]
        totals=[a+b for a,b in zip(totals,cnt)]
        changes=[x for j,x in enumerate(goals)if j==0 or x!=goals[j-1]]
        if i>=3:assert changes==[55,5,55,30,55,5]
        results.append(dict(i=i,n=len(goals),axes=axes,targets=jaw,counts=cnt,changes=changes))
        print('archive',i,len(goals),cnt,changes,flush=True)
    assert sum(totals)==3913 and min(totals)>0
    return dict(windows=results,totals=totals)
@torch.inference_mode()
def test(paths):
    assert cfg==check_base(s)
    cv2.setNumThreads(1)
    hashes=read(ROOT/'staged.json')['hashes']
    assert all(digest(s/n)==v for n,v in hashes.items())
    model=runner.load_policy(cfg)
    assert type(model)==ready_predictor.I2Ready and model.name=='A23'
    print('loaded',action,flush=True)
    sample=loadcase(paths[3])[1](0,0)
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    timing=[]
    result=validation(model,timing)if action=='stage'else archives(model,paths,timing)
    assert all(digest(s/n)==v for n,v in hashes.items())
    record(ROOT/(action+'_preview.json'),dict(profile=ID,phase=action,model='A23',epoch=13,arm_epoch=15,
          n=len(timing),pipeline=pipeline,hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
          mock_targets=goals,decoded_mm=packets,ms_p50_p95_p99_max=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
          source=digest(Path(__file__)),hashes=hashes,**result))
    print('PASS',action,len(timing),flush=True)
if __name__=='__main__':test(list(map(Path,sys.argv[3:])))
