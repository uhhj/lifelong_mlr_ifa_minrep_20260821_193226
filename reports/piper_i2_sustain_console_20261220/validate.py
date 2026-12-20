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
import runner, ready_predictor, i1_schedule, sustain_predictor
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule,sustain_predictor))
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
    assert plan['arm_model']=='sustain' and plan['arm_step']==1560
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
    assert info['plan']['arm_step']==1560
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
from functools import lru_cache
SOURCES=[["20261220_150317","884f7dd15e6f9e2a789c3af1f4ae85193c853596d6be03cc91e099080fc0a921","693377500515b8500dc9246a38649fee86f697c4b336cdabe410899e290b1dd9",261],["20261220_150417","91fa7c3f0b7b20f5b2eb8ceac0a0ccce9986b8a78d05d7d055c6e6330aafacfa","112b61053b10cd26238d3a09d1c0a74f403e48affc81d5587f6906aee9cdd216",214],["20261220_150631","12c0698faa8936d82c4e780bc1e8c7053e3cfcca82e8ddadbc36646f7d5c76a1","99d816180133a25b1d5716308590ac5240b1adb06fdd8cc00003054e71079e57",172],["20261220_150738","3efd0e60c8d559e5a667f9f1f6bf9892879b3d336451018678f9ebc040744b6e","40442ba4fbd108de4b1c177c6c6f37f4e64b2f1d9cb228b18f9b230e09057c71",278],["20261220_150902","7de73f987d4501ab04a925b10ff9b2ef35d69719e26348182746270215252608","88cf01608759a882e6d01cbde1e06824fc5a50129c00bf4cc0eb714d2057774d",203],["20261217_205040","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3","c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89",704]]
def file(i):
    stamp,f,g,n=SOURCES[i]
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


def replay(model,timing,short=False):
    data=read(TRAIN/'sustain_field.json')
    prior=read(TRAIN/'sustain_verification.json')
    assert prior['weight']==EXPECT and len(data['trials'])==len(SOURCES)==6
    rows=[]
    for i,item in enumerate(prior['records']):
        rec=Recorded(i)
        cp=TRAIN/f'sustain_{i}_private.pt'
        assert digest(cp)==data['caches'][i]
        refdata=torch.load(cp,weights_only=True,map_location='cpu')
        assert item['inputs']==SOURCES[i][2] and refdata['hash']==SOURCES[i][1]
        assert len(rec.sent)==len(refdata['p'])==item['rows']==data['trials'][i]['n']
        model.reset_history()
        sess=viewer()
        out=[];goals=[];ts0=len(timing)
        for j in range(10 if short else len(rec.sent)):
            vec,goal=infer(model,sess,*rec.payload(j),timing)
            out.append(vec+[goal]);goals.append(goal)
            assert model.trace['m6_stage']==int(refdata['phase'][j])
            assert model.trace['component']==int(refdata['component'][j])
            assert np.array_equal(model.trace['jaw_logits'],refdata['logits'][j].numpy())
            assert torch.equal(model.conditioned[0],refdata['z'][j])
        a=np.asarray(out,dtype=np.float64)
        refvec=refdata['p'].numpy()[:len(out)]
        err=float(abs(a[:,:6]-refvec[:,:6]).max())
        assert err<1.e-10 and np.array_equal(a[:,6],refvec[:,6])
        changes=[g for j,g in enumerate(goals)if not j or g!=goals[j-1]]
        rows.append(dict(trial=i+1,n=len(goals),counts=[goals.count(u)for u in (5,30,55)],
             axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),
             changes=changes,max_error_rad=err,component=True,embedding=True,
             same_arm_as_selected=True,same_logits_as_a23=True,phase=True,
             hash=SOURCES[i][1],inputs=SOURCES[i][2],cache=data['caches'][i],
             latency_ms=np.percentile(timing[ts0:],[50,95,100]).round(4).tolist()))
        print('replay',i+1,len(goals),changes,err,flush=True)
        if short:return rows
    assert [x['n']for x in rows]==[261,214,172,278,203,704]
    return dict(windows=rows)
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==45
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.70)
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
    assert type(model)==sustain_predictor.Sustain and model.first.name=='A23' and model.history is model.first.history
    print('loaded',action,flush=True)
    sample=loadcase(file(0))[1](0,0)
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    smoke = replay(model,[],short=True) if action=='stage' else []
    timing=[]
    result=validation(model,timing)if action=='stage'else replay(model,timing)
    assert all_hash(s)==before
    payload=dict(profile=ID,phase=action,head='A23',jaw_epoch=13,epoch=15,step=1560,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],smoke=smoke,peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==8 and len(timing)==3408
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
