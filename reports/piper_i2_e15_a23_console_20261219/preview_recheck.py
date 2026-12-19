"""Read-only replay of the completed full windows of the later preview."""
import sys, time, hashlib, json, collections
from pathlib import Path
from types import SimpleNamespace as NS

import cv2, torch, numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'i2_e15_ready_20261218'
KEY='I2-MLR-IFA-E15-A23-20261218'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x)for x in p.read_bytes().splitlines()if x]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x):return np.percentile(x,[0,50,95,99,100]).round(4).tolist()
@torch.inference_mode()
def run(station,path):
    cv2.setNumThreads(1)
    sys.path[:0]=[str(station),str(BASE)]
    import runner
    from ready_predictor import I2Ready
    audit=read(HERE/'deployment.json')
    assert all(sha(station/k)==h for k,h in audit['registry']['hashes'].items())
    profile=runner.PROFILES[KEY]
    assert profile==rows(path)[0]['policy'] and KEY in path.name
    inputs=path.with_suffix('')/'inputs.jsonl'
    source=rows(inputs)
    logs=rows(path)
    scored=[x for x in logs if x.get('event')=='prediction']
    good=[x for x in source if x['plan']['ready']]
    assert len(good)==193 and [x['stamp']for x in good]==[x['stamp']for x in scored]
    assert not any(x.get('sent')or x.get('pika_write_sent') for x in logs)
    t0=time.perf_counter()
    model=runner.load_policy(profile)
    assert type(model)==I2Ready
    load=time.perf_counter()-t0
    print('loaded',round(load,3),flush=True)
    cache={}
    def item(row):
        name=row['images']['model']
        if name not in cache:
            pixels=cv2.cvtColor(cv2.imread(str(inputs.parent/name)),cv2.COLOR_BGR2RGB)
            cache[name]=np.stack(np.hsplit(pixels,2))
        return cache[name]
    def prepare(x,execution):
        pix=np.stack([item(q)for q in x['window']])
        query=dict(q=x['q'],state_rows=x['plan']['state_rows'],execution=execution,mode_at_query='preview')
        pairs=[tuple(q['cameras'][view]['sequence']for view in ('external','wrist'))for q in x['window']]
        return pix,query,x['history'],pairs
    # Keep disk reads outside the timed predictor interval.
    for w in good:
        for z in w['window']:item(z)
    model.reset_history()
    latency=[]; motion=[];targets=[];chosen=[];errors=[];changed=[];previous=set()
    sess=runner.Session(NS(active=False),None,lambda a:None,0,b3_tracking=True,profile=profile)
    for j,(x,row) in enumerate(zip(good,scored)):
        args=prepare(x,0)
        current={(k,v) for k,v in zip(args[2],args[3])}
        changed.append(len(current-previous));previous=current
        tick=time.perf_counter_ns()
        pred=model.predict_window(*args)
        latency.append((time.perf_counter_ns()-tick)/1.e6)
        assert model.trace['ready'] and model.trace['history']==8
        assert not model.trace['missing_state_indices']
        msg=dict(stamp=x['stamp'],q=x['q'],p=pred,full=True,i1_plan=dict(m6_stage=model.trace['m6_stage'],m5_weight=0.))
        sess.requested=msg['stamp']
        out=sess.prediction(msg,msg['stamp']+1_000_000)
        assert not out.get('sent') and not out.get('pika_write_sent') and out['mode']=='preview'
        errors.append(float(np.max(np.abs(np.subtract(pred[:6],row['p'][:6])))))
        targets.append(int(pred[6]!=row['pika_target_mm'] or out['pika_target_mm']!=row['pika_target_mm']))
        chosen.append(int(model.trace['component']!=x['plan']['component']))
    result=dict(source=sha(Path(__file__)),profile=KEY,mode='offline',hardware_commands=0,
                raw_sha=sha(path),input_sha=sha(inputs),windows=len(good),preparation_seconds=round(load,3),
                arm_max_rad=max(errors),arm_unequal=sum(x!=0 for x in errors),component_changes=sum(chosen),
                jaw_changes=sum(targets),new_pairs=dict(collections.Counter(changed)),quantiles=[0,50,95,99,100],
                predictor_ms=pct(latency),after_warmup_ms=pct(latency[1:]),
                recorded_observation_to_prediction_ms=pct([(x['predicted_ns']-x['stamp'])/1.e6 for x in good]))
    with (HERE/'preview_recheck.json').open('x')as f:f.write(json.dumps(result,allow_nan=False)+'\n')
    print('done',result,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
