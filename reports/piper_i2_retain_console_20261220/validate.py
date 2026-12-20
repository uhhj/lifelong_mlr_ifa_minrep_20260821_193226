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
import retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule,sustain_predictor,retain_predictor))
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
    assert (plan['arm_model'],plan['arm_step']) in [('steady',1440),('sustain',1560)] and plan['retain_epoch']==15 and plan['jaw_parent_epoch']==13
    assert plan['history']==8 and plan['policy_stage']=='MLR+IFA I2 A23-Retain15'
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
    assert [r['n'] for r in results]==[r['n']for r in proof['windows']] and len(goals)==3408
    fingerprint=tensorhash(np.asarray(goals,dtype='<i8'))
    return dict(windows=results,targets=fingerprint,axes=tensorhash(np.asarray(xyz)))
from functools import lru_cache
SOURCES=read(BUNDLE/'lock.json')['records']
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
    source=read(BUNDLE/'archive_private.json')
    fixed=read(BUNDLE/'final_fixed.json')
    data=BUNDLE/'final_fixed_private.pt'
    assert digest(data)==fixed['raw'] and len(SOURCES)==len(fixed['replay'])==8
    db=torch.load(data,weights_only=True,map_location='cpu')
    rows=[]
    for i,item in enumerate(source):
        rec=Recorded(i)
        cp=BUNDLE/f'archive_{i}.pt'
        assert digest(cp)==item['cache']
        b=torch.load(cp,weights_only=True,map_location='cpu')
        assert [item[k]for k in ('window','log','inputs','n')]==SOURCES[i]
        assert len(rec.sent)==len(b['steady'])==item['n']
        model.reset_history()
        sess=viewer()
        out=[];goals=[];ts0=len(timing);logits=[];stages=[];switches=[]
        w=db[f'{i}_new_w'].numpy()
        pull=np.maximum.accumulate(w==5)
        for j in range(10 if short else len(rec.sent)):
            vec,goal=infer(model,sess,*rec.payload(j),timing)
            out.append(vec+[goal]);goals.append(goal)
            phase=int(model.trace['m6_stage'])
            assert phase==int(db[f'{i}_new_stage'][j])
            stages.append(phase)
            logits.append(model.trace['jaw_logits'])
            assert goal==w[j] and model.transferred==bool(pull[j]),(i,j,goal,w[j])
            assert model.trace['arm_model']==('sustain' if pull[j] else 'steady')
            if model.trace['arm_handoff']:switches.append(j)
        a=np.asarray(out,dtype=np.float64)
        refvec=np.where(pull[:,None],b['sustain'].numpy(),b['steady'].numpy())[:len(out)]
        err=float(abs(a[:,:6]-refvec).max())
        assert err<1.e-10 and np.array_equal(a[:,6],w[:len(a)]),(i,err)
        z=np.asarray(logits,dtype=np.float32)
        margin=z[:,0]-z[:,1:].max(1)
        diff=float(np.max(abs(margin-db[f'{i}_new_margin'].numpy()[:len(out)])))
        assert diff<.002
        changes=[[j,g]for j,g in enumerate(goals)if not j or g!=goals[j-1]]
        assert changes==[x for x in fixed['replay'][i]['new']['changes']if x[0]<len(out)]
        assert switches==[k for k,g in changes if g==5][:1]
        rows.append(dict(trial=i+1,n=len(goals),counts=[goals.count(u)for u in (5,30,55)],
             axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),
             changes=changes,max_error_rad=err,first_handoff=switches,max_margin_difference=diff,
             goal_differences=0,arm_differences=0,phase_differences=0,phase_hash=tensorhash(np.array(stages,dtype='<i8')),
             hash=SOURCES[i][1],inputs=SOURCES[i][2],cache=item['cache'],
             latency_ms=np.percentile(timing[ts0:],[50,95,100]).round(4).tolist()))
        print('replay',i+1,len(goals),changes,err,diff,flush=True)
        if short:return rows
        if switches:
            # Switch to preview without an explicit history reset.
            img,q,t,seq=rec.payload(0)
            y=model.predict_window(img,dict(q,execution=0,mode_at_query='preview'),t,seq)
            assert y==out[0] and not model.transferred and model.trace['arm_model']=='steady'
            y=model.predict_window(img,q,t,seq)
            assert y==out[0] and not model.transferred
    assert [x['n']for x in rows]==[201,128,261,214,172,278,203,704]
    return dict(windows=rows)
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==46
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
    assert type(model)==retain_predictor.Retain and model.first.name=='A23-Retain15' and model.history is model.first.history
    print('loaded',action,flush=True)
    sample=loadcase(file(0))[1](0,0)
    pipeline=transport(model,sample)
    packets=packet_test(s)
    goals=dispatch_test(cfg,None)
    assert packets==ref['packet']and goals==ref['goals']
    print('offline transport passed',flush=True)
    smoke = replay(model,[],short=True)
    timing=[]
    result=replay(model,timing) if action=='stage' else validation(model,timing)
    assert all_hash(s)==before
    payload=dict(profile=ID,phase=action,head='A23-Retain',jaw_epoch=15,parent_jaw_epoch=13,epoch=15,step=1560,
        approach=cfg['approach'],residual=cfg['retain_step'],manifest=MANIFEST,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],smoke=smoke,peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==8 and len(timing)==2161
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
