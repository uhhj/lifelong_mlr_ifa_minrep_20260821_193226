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
import settle_predictor, retain_predictor, runner, ready_predictor, i1_schedule, sustain_predictor
from mock_run import packet_test,dispatch_test,loadcase
assert all(Path(m.__file__).resolve().parent==s for m in (runner,ready_predictor,i1_schedule,sustain_predictor,retain_predictor,settle_predictor))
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
    assert (plan['arm_model'],plan['arm_step']) in [('steady',1440),('settle_held',1560)] and plan['retain_epoch']==15 and plan['jaw_parent_epoch']==13
    assert plan['settle_model']=='Settle-Held' and abs(sum(plan['settle_weights'])-1.)<1.e-5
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
    n=len(rgb);goals=[];results=[];xyz=[];stages=[];mixtures=[];logits=[]
    oracle=read(ROOT/'oracle.json')
    assert digest(ROOT/'oracle_private.npz')==oracle['digest']
    db=np.load(ROOT/'oracle_private.npz')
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
            stages.append(model.trace['m6_stage'])
            mixtures.append(model.trace['settle_weights'])
            logits.append(model.trace['jaw_logits'])
        goals+=widths
        results.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[widths.count(t)for t in (5,30,55)]))
        print('validation',len(results),len(goals),flush=True)
    assert [r['n'] for r in results]==[r['n']for r in proof['windows']] and len(goals)==3408
    fingerprint=tensorhash(np.asarray(goals,dtype='<i8'))
    delta=abs(np.asarray(xyz)-db['axes'])
    mx=float(np.max(delta));mp=float(np.max(abs(np.asarray(mixtures)-db['p'])))
    dz=float(np.max(abs(np.asarray(logits)-db['logits'])))
    print('validation deviations',mx,mp,dz,sum(db['w']!=goals),sum(db['phase']!=stages),flush=True)
    phase=tensorhash(np.asarray(stages,dtype='<i8'))
    assert phase==oracle['stage'] and fingerprint==oracle['goals'] and [j['counts']for j in results]==oracle['episode_counts']
    assert mx<1.e-6 and mp<1.e-4 and dz<.002
    return dict(windows=results,targets=fingerprint,axes=tensorhash(np.asarray(xyz)),phase_hash=phase,
                max_error_rad=mx,max_probability_error=mp,max_logit_error=dz,reference_matches=True)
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
    original=read(BUNDLE/'reconstructed.json')
    fixed=read(BUNDLE/'held_fixed.json')
    assert len(SOURCES)==len(fixed)==len(original)==5
    rows=[]
    for i,item in enumerate(original):
        rec=Recorded(i)
        src=BUNDLE/f'held_private_decisions{i}.pt'
        assert digest(src)==fixed[i]['private']
        db=torch.load(src,weights_only=True,map_location='cpu')
        g=db['model']
        w=np.array([5,30,55])[g['code'].numpy()]
        pull=np.maximum.accumulate(w==5)
        assert len(rec.sent)==len(w)==item['rows'] and item['stamp']==SOURCES[i][0]
        model.reset_history()
        sess=viewer()
        out=[];goals=[];ts0=len(timing);logits=[];stages=[];switches=[];probs=[];held=[]
        images=hashlib.sha256()
        for j in range(10 if short else len(w)):
            payload=rec.payload(j)
            images.update(payload[0].tobytes())
            vec,goal=infer(model,sess,*payload,timing)
            out.append(vec+[goal]);goals.append(goal)
            tr=model.trace
            phase=int(tr['m6_stage'])
            assert phase==int(g['route'][j]),(i,j,phase,int(g['route'][j]))
            stages.append(phase)
            logits.append(tr['jaw_logits'])
            probs.append(tr['settle_weights'])
            held.append(tr['settle_loss'])
            assert goal==w[j] and model.transferred==bool(pull[j]),(i,j,goal,w[j])
            assert tr['arm_model']==('settle_held' if pull[j] else 'steady')
            if tr['arm_handoff']:switches.append(j)
            assert np.isfinite(vec).all()
            assert np.max(abs(db['directions']['contact'][j].numpy()-vec))<1.e-6, (i,j)
        a=np.asarray(out,dtype=np.float64)
        refvec=db['directions']['contact'].numpy()[:len(out)]
        err=float(abs(a[:,:6]-refvec).max())
        assert err<1.e-6 and np.array_equal(a[:,6],w[:len(a)]),(i,err)
        def delta(z,name):
            return float(abs(np.asarray(z)-g[name].numpy()[:len(out)]).max())
        diff=delta(logits,'raw')
        mp=delta(probs,'prob')
        mw=delta(held,'weight')
        assert diff<.002 and max(mp,mw)<1.e-4,(i,diff,mp,mw)
        changes=[[j,y]for j,y in enumerate(goals)if not j or y!=goals[j-1]]
        assert changes==[[0,55]]+[x for x in fixed[i]['summary']['contact']['decisions']if x[0]<len(out)]
        assert switches==[k for k,y in changes if y==5][:1]
        assert np.array_equal(a[~pull[:len(a)],:6],refvec[~pull[:len(a)]])
        if not short:assert images.hexdigest()==item['image_digest']
        rows.append(dict(trial=i+1,n=len(goals),counts=[goals.count(u)for u in (5,30,55)],
             axes=tensorhash(a[:,:6]),targets=tensorhash(a[:,6].astype('<i8')),
             changes=changes,max_error_rad=err,first_handoff=switches,max_logit_error=diff,
             max_probability_error=mp,max_recovery_error=mw,identical_approach=int(sum(~pull[:len(out)])),
             goal_differences=0,phase_differences=0,phase_hash=tensorhash(np.array(stages,dtype='<i8')),
             hash=SOURCES[i][1],inputs=SOURCES[i][2],cache=fixed[i]['private'],images=images.hexdigest(),
             latency_ms=np.percentile(timing[ts0:],[50,95,100]).round(4).tolist()))
        print('replay',i+1,len(goals),changes,err,diff,flush=True)
        if short:return rows
        if switches:
            img,q,t,seq=rec.payload(0)
            for session in (0,1):
                y=model.predict_window(img,dict(q,execution=session,mode_at_query='preview' if session==0 else 'execute'),t,seq)
                assert y==out[0] and not model.transferred and model.trace['arm_model']=='steady'
                assert model.trace['settle_weights']==probs[0] and model.trace['jaw_logits']==logits[0]
    assert [x['n']for x in rows]==[455,210,320,269,704]
    return dict(windows=rows,reset_checks=10)
@torch.inference_mode()
def test():
    assert cfg==check_base(s) and check_entry(s)==47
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
    assert type(model)==settle_predictor.SettleHeld and model.first.name=='A23-Retain15' and model.history is model.first.history
    print('loaded',action,flush=True)
    sample=Recorded(0).payload(0)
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
        transition=cfg['settle_transition'],held=cfg['settle_held'],approach=cfg['approach'],residual=cfg['retain_step'],manifest=MANIFEST,
        n=len(timing),sha256=EXPECT,step_file_sha=HEAD,pipeline=pipeline,
        hardware_commands=0,transport='Pika USB 0x17',duration=cfg['duration'],
        dispatch_mm=goals,decoded_mm=packets,latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),
        source=digest(Path(__file__)),registry=before[REG],adapter=before[MODULE],runner=before[RUN],smoke=smoke,peak_mib=torch.cuda.max_memory_reserved()//1048576,execution='mock',**result)
    if action=='stage':
        assert len(result['windows'])==5 and len(timing)==1958
        payload['native_can_offline_verified']=True
        record(s/PROOF,payload)
    record(ROOT/(action+'_preview.json'),payload)
    print('PASS',action,len(timing),payload['latency_ms'],flush=True)
if __name__=='__main__':test()
