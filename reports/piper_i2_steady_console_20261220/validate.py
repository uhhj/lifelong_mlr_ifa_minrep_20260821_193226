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
    n=len(rgb);goals=[];results=[];xyz=[]
    proof=read(s/('verified-'+REF+'.json'))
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
            arm,goal=infer(model,sess,im.transpose(0,1,3,4,2),req,list(map(int,ts)),seq,timing)
            widths.append(goal);xyz.append(arm)
        goals+=widths
        results.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[widths.count(t)for t in (5,30,55)]))
        print('validation',len(results),len(goals),flush=True)
    assert results==proof['windows'] and len(goals)==3408
    fingerprint=tensorhash(np.asarray(goals,dtype='<i8'))
    assert fingerprint==proof['compare']['intent_hash']
    return dict(windows=results,targets=fingerprint,axes=tensorhash(np.asarray(xyz)))
def replay(model,timing):
    sys.path.append(str(TRAIN))
    from archive import Log
    import field
    from catalog import HERE
    assert HERE==s and s==TRAIN.parents[1]/'piper_test_console_pika_b1_full_v1'
    items=field.field_data()
    prior=read(TRAIN/'verified2.json')
    assert prior['sha']==EXPECT
    results=[]
    for i,(refdata,old) in enumerate(zip(items,prior['observations'])):
        seq=Log(i)
        assert len(seq.rows)==old['n']==len(refdata['p'])
        expected=field.forecast(model.core.net.policy_head.head,refdata)
        model.reset_history()
        sess=viewer()
        arm=[];goals=[]
        for j in range(len(seq.rows)):
            pix,q,ts,pairs=seq.args(j)
            assert np.all(np.diff(np.asarray(pairs),axis=0)==1)
            vec,goal=infer(model,sess,pix,q,ts,pairs,timing)
            arm.append(vec);goals.append(goal)
            assert model.trace['m6_stage']==int(refdata['stage'][j])
            assert np.array_equal(model.trace['jaw_logits'],refdata['logits'][j].numpy())
        assert np.array_equal(expected,np.asarray(arm))
        assert np.array_equal(refdata['p'][:,6].numpy(),np.asarray(goals))
        changes=[g for j,g in enumerate(goals)if not j or g!=goals[j-1]]
        assert changes==[e[2]for e in old['goals']]
        results.append(dict(i=i,n=len(goals),counts=[goals.count(u)for u in (5,30,55)],
            axes=tensorhash(np.asarray(arm)),targets=tensorhash(np.asarray(goals,dtype='<i8')),
            changes=changes,same_arm_as_selected=True,same_logits_as_a23=True))
        print('replay',i,len(goals),changes,flush=True)
    assert [x['n']for x in results]==[148,142,704]
    return dict(windows=results)
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==44
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.70)
    cp=torch.load(WORK/cfg['checkpoint'],map_location='cpu',mmap=True,weights_only=True)
    assert cp['specialization']==dict(name='steady',updates=1440,base=PARENT,jaw=HEAD)
    best=torch.load(TRAIN/'steady_best.pt',map_location='cpu',mmap=True,weights_only=True)
    assert best['updates']==1440 and len(best['model'])==12
    assert all(torch.equal(cp['decoder']['policy_head.'+k],v)for k,v in best['model'].items())
    before=all_hash(s)
    assert before[REG]==read(ROOT/'stage.json')['registry']
    model=runner.load_policy(cfg)
    assert type(model)==ready_predictor.I2Ready and model.name=='A23'
    print('loaded',action,flush=True)
    sample=loadcase(Path(sys.argv[3]))[1](0,0)
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    timing=[]
    result=validation(model,timing)if action=='stage'else replay(model,timing)
    assert all_hash(s)==before
    payload=dict(profile=ID,phase=action,head='A23',jaw_epoch=13,epoch=15,step=1440,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==8 and len(timing)==3408
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
