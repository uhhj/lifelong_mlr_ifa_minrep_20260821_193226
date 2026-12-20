"""Extract paired executed windows in memory. Output is strictly local to the analysis."""
from pathlib import Path
import json,sys,hashlib
from datetime import datetime,timezone,timedelta
from collections import Counter
S=Path(sys.argv[1])
LOGS=S.parent/'policy_runs'
STAMPS=["20261220_211928","20261220_212020","20261220_150317","20261220_150417","20261220_150631","20261220_150738","20261220_150902","20261217_205040"]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(x)for x in p.open('rb') if x.strip()]
def getfile(st):
    path,=LOGS.glob(st+'_*I2-*.jsonl')
    return path
def trial(st):
    file=getfile(st)
    root=file.with_suffix('')
    rows=lines(file);head=rows[0]
    start,=[a for a in rows if a['event']=='start']
    end=rows[-1]
    assert end['event']=='end'
    tx=[r for r in rows if r.get('sent')]
    t=start['mono_ns']
    data=lines(root/'inputs.jsonl')
    by={x['stamp']:x for x in data if x['mode_at_query']=='execute'}
    clock=(head['wall_ns']+t-head['mono_ns'])/1.e9
    wall=datetime.fromtimestamp(clock,timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
    names=['external','wrist']
    allseq=[{},{}]
    saved=[];ext=[]
    for a in tx:
        d=by[a['stamp']]
        h=d['window'];tr=d['plan']
        seq=[[u['cameras'][k]['sequence'] for u in h] for k in names]
        for i in range(2):
            for u in h:allseq[i][u['cameras'][names[i]]['sequence']]=u['cameras'][names[i]]['host_monotonic_ns']
        if st in STAMPS[:2]:
            assert head['policy']['sha256']=='5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74'
            assert head['policy']['jaw_step']['sha256']=='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
            assert tr['arm_model']=='sustain' and tr['arm_step']==1560
            assert a['p']==d['p'] and a['q']==d['q']
            assert len(h)==8 and all(len(g)==8 and g==list(range(g[0],g[0]+8)) for g in seq)
            assert not tr['missing_state_indices']
        f=a['gripper_at_image']
        saved.append(dict(ms=(a['mono_ns']-t)/1.e6,cam=(a['stamp']-t)/1.e6,q=a['q'],m=a['measured_at_send'],
            p=a['p'],u=a['sent'],stage=a['i1_plan'].get('m6_stage'),control=a.get('pika_write_sent'),
            jaw=tr.get('jaw_logits'),component=tr.get('component'),current=f['current_ma'],status=f['status'],
            skew=d['skew_ns']/1.e6,seq=[s[-1] for s in seq],reduce=len(a.get('tracking_reductions',[])),
            image=a['images']['scene'],age=(a['stamp']-f['stamp_ns'])/1.e6,
            qage=(a['stamp']-a['feedback_ns']['joint_last_ns'])/1.e6))
    if st in STAMPS[:2]:
        for i,k in enumerate(names):
            f=root/('camera_timing_'+k+'.jsonl')
            a=[r for r in lines(f)if r['kind']=='frame' and min(allseq[i])<=r['sequence']<=max(allseq[i])]
            idx=[p['device_frame_counter']for p in a]
            ext.append(dict(n=len(a),min=min(allseq[i]),max=max(allseq[i]),meta=Counter(p['metadata_status']for p in a),
                nonconsecutive=sum(int(v!=u+1)for u,v in zip(idx,idx[1:]) if u!=None and v!=None),
                unique=len(allseq[i]),sha=sha(f)))
    return dict(st=st,log=sha(file),inputs=sha(root/'inputs.jsonl'),wall=wall,initial=start['initial'],version=head['policy']['version'],
        duration=(end['mono_ns']-t)/1.e9,detail=end.get('detail'),extra=ext,rows=saved)
if __name__=='__main__':
    print(json.dumps([trial(st)for st in STAMPS],separators=(',',':'),allow_nan=False))
