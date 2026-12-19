"""Compare unmodified and cached E15 across an archived preview. No device I/O."""
from pathlib import Path
import sys, time, json, hashlib, collections, importlib.util
import numpy as np, cv2, torch
from types import SimpleNamespace as NS
here=Path(__file__).resolve().parent
initial=here.parent/'i2_e15_a23_console_20261219'
station=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(station),str(initial)]
import runner
from preview_recheck import KEY, rows, sha, pct, read


def load(file):
    spec=importlib.util.spec_from_file_location('paired_predictor',file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.I2Ready(runner.PROFILES[KEY])


def unique(path,record):
    with path.open('x') as f:
        f.write(json.dumps(record,allow_nan=False,indent=2)+'\n')


def edge_cases(base,fast,sample):
    pix,query,stamps,seq=sample
    for model in (base,fast):model.reset_history()
    results=[]
    def check(label,expected,pixels=pix,req=query,t=stamps,pairs=seq):
        ref=base.predict_window(pixels,req,t,pairs)
        out=fast.predict_window(pixels,req,t,pairs)
        assert ref==out and base.trace==fast.trace,label
        if fast.trace['ready']:
            count=int((fast.core.schedule.numpy()[16:]>=16).sum())
            assert torch.equal(base.core.visual,fast.core.visual)
            assert torch.equal(base.core.latent,fast.core.latent)
            assert torch.equal(base.memory,fast.memory)
            assert count==expected,(label,count)
        else:
            assert not fast.core.previous_frames and expected is None
        results.append([label,expected])
    check('cold',16)
    check('identical',0)
    other=pix.copy()
    other[3,1]=255-other[3,1]
    check('same_id_new_pixels',1,pixels=other)
    check('pixel_reversion',1)
    state=[list(x)for x in query['state_rows']]
    state[-1][-1]=+30.
    check('new_state',0,req=dict(query,state_rows=state,q=state[-1]))
    changed=list(seq)
    changed[0]=(changed[0][0]+10000,changed[0][1])
    check('one_camera_rematch',1,pairs=changed)
    check('restore_pairing',1)
    check('exchange_views',16,pixels=pix[:,::-1].copy())
    check('original_views',16)
    check('short_history',None,pixels=pix[:6],t=stamps[:6],pairs=seq[:6])
    check('after_short',16)
    check('new_execution',16,req=dict(query,execution=1))
    check('back_to_preview',16)
    state[2]=None
    check('existing_interpolation',0,req=dict(query,state_rows=state))
    for m in (base,fast):m.reset_history()
    check('manual_reset',16)
    return results


@torch.inference_mode()
def main(path,candidate,out):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    installed=read(initial/'deployment.json')
    original=here/'backup'/'ready_predictor.py'
    assert sha(original)==installed['registry']['hashes']['ready_predictor.py']
    profile=runner.PROFILES[KEY]
    folder=path.with_suffix('')
    source=folder/'inputs.jsonl'
    logs=rows(path)
    assert logs[0]['policy']==profile and logs[-1]['outcome']=='preview'
    inputs=rows(source)
    records=[z for z in logs if z['event']=='prediction']
    assert [x['stamp']for x in inputs if x['plan']['ready']]==[z['stamp']for z in records]
    responses={z['stamp']:z for z in records}
    accepted=[z['mono_ns']for z in logs if z['event']=='start_confirmed']
    chosen=[next(i for i,r in enumerate(records) if r['stamp']>=x)for x in accepted]
    cache={}
    def item(row):
        name=row['images']['model']
        if name not in cache:
            pixels=cv2.cvtColor(cv2.imread(str(folder/name)),cv2.COLOR_BGR2RGB)
            cache[name]=np.stack(np.hsplit(pixels,2))
        return cache[name]
    def prepare(x):
        pix=np.stack([item(q)for q in x['window']])
        query=dict(q=x['q'],state_rows=x['plan'].get('state_rows',[]),execution=0,mode_at_query='preview')
        pairs=[tuple(q['cameras'][view]['sequence']for view in ('external','wrist'))for q in x['window']]
        return pix,query,x['history'],pairs
    for x in inputs:
        for z in x['window']:item(z)
    print('images loaded',len(cache),flush=True)
    if (station/'ready_predictor.py').read_bytes()==original.read_bytes():base=runner.load_policy(profile)
    else:base=load(original)
    print('baseline loaded',flush=True)
    if candidate.resolve()==(station/'ready_predictor.py').resolve():fast=runner.load_policy(profile)
    else:fast=load(candidate)
    print('candidate loaded',flush=True)
    def viewer():return runner.Session(NS(active=False),None,lambda row:None,0,b3_tracking=True,profile=profile)
    sessions=[viewer(),viewer()]
    old=[];new=[]; batches=[];bad=collections.Counter();errors=[];seen=0
    trial=[]
    for i,x in enumerate(inputs):
        args=prepare(x)
        result=[None,None];clock=[None,None]
        for k in ((0,1) if i%2==0 else (1,0)):
            model=[base,fast][k]
            tick=time.perf_counter_ns()
            prediction=model.predict_window(*args)
            clock[k]=(time.perf_counter_ns()-tick)/1e6
            result[k]=prediction
        if not x['plan']['ready']:
            assert not base.trace['ready'] and not fast.trace['ready'] and result[0]==result[1]==x['q']
            continue
        assert base.trace['ready'] and fast.trace['ready']
        ref=responses[x['stamp']]
        if result[0]!=ref['p']:bad['reference']+=1
        if result[1][:6]!=result[0][:6]:bad['axes']+=1
        if result[1][6]!=result[0][6]:bad['jaw']+=1
        errors.append(max(abs(a-b) for a,b in zip(result[0],result[1])))
        for name in ('point','component','m6_stage','jaw_logits','jaw_goal_mm','state_rows','missing_state_indices','history'):
            if base.trace[name]!=fast.trace[name]:bad[name]+=1
            if base.trace[name]!=x['plan'][name]:bad['record_'+name]+=1
        for k,model in enumerate((base,fast)):
            msg=dict(stamp=x['stamp'],q=x['q'],p=result[k],full=True,i1_plan=dict(m6_stage=model.trace['m6_stage'],m5_weight=0.))
            sess=sessions[k];sess.requested=msg['stamp']
            z=sess.prediction(msg,msg['stamp']+1_000_000)
            assert not z.get('sent') and not z.get('pika_write_sent') and z['mode']=='preview'
            if z['pika_target_mm']!=ref['pika_target_mm']:bad['route'+str(k)]+=1
        if seen in chosen:trial.append([seen,*[round(t,4)for t in clock]])
        seen+=1
        old.append(clock[0]);new.append(clock[1])
        batches.append(next(k for k,v in fast.core.graphs.items()if v==fast.core.graph))
    edges=edge_cases(base,fast,prepare(inputs[10]))
    res=dict(edges=edges,profile=KEY,source=sha(Path(__file__)),old=sha(original),new=sha(candidate),raw=sha(path),inputs=sha(source),
        windows=len(old),partial=len(inputs)-len(old),hardware_commands=0,
        quantiles=[0,50,95,99,100],base_ms=pct(old),cached_ms=pct(new),changes=dict(bad),
        max_error=max(errors),trials=trial,batches=dict(collections.Counter(batches)),
        peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    print('done',res,flush=True)
    unique(here/(out+'.json'),res)
    assert not bad and len(old)==193
if __name__=='__main__':main(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
