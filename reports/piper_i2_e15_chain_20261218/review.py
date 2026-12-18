"""Read-only recomputation of selection and reported comparisons."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
prior=root.parent/'piper_i2_e15_recovery_20261218'
v=read(root/'verification.json')
for name,digest in v['sources'].items():
    assert hashlib.sha256((root/name).read_text().encode()).hexdigest()==digest
s=v['selection']
old=read(prior/'verification.json')
assert v['base']==s['base']==old['base']
assert v['model']==s['sha256']==v['files']['chain.pt']
assert s['parent']==old['model']==v['parent']
assert v['phase'] and v['station_unchanged'] and v['files']['selection.json']==v['field']['selection']
assert len(s['curve'])==30 and max(s['curve'],key=lambda r:r['chain_score'])==s['best']
assert s['best']['epoch']==18
assert sum(s['protocol']['groups'])==30*81*128
assert sum(x[1]for x in s['protocol']['candidates_top'])==1905
for x in s['curve']+[s['baseline'],v['test']['chain'],v['test']['parent']]:
    h=x['chain'];n=h['n']
    f1=2*x['hits']/(x['actual']+x['expected'])
    assert math.isclose(f1,x['event_f1']) and n==8
    assert math.isclose(x['recovery'],x['counts']['recovery'][0]/x['counts']['recovery'][1])
    score=(.25*h['episodes']/n+.25*h['segments']/(2*n)+.10*h['correct_after_close']/(2*n)
        +.10*h['approach']/(2*n)+.15*x['recovery']+.10*f1+.05*(1-h['extra_switch']/(2*n)))
    assert math.isclose(score,x['chain_score'])
logs=v['field']['rows']
assert len(logs)==8 and sum(x['n']for x in logs)==3913
assert sum(x['n']for x in logs if 'arm_tip_error_mm'in x)==1200
assert all(err<1e-5 for x in logs for key,err in x.items()if 'error'in key)
assert [x['sha256']for x in logs]==[x['sha256']for x in old['field']['rows']]
for k,val in old['test']['new'].items():assert v['test']['parent'][k]==val
def calc(rows):
    out=dict(early_runs=sum(x['early']>0 for x in rows),early_frames=sum(x['early']for x in rows),
        switches=sum(x['switch']for x in rows),contact_open=sum(x.get('contact',0)for x in rows))
    for tag,count in [('handle',334),('cube',480)]:
        seg=[x[tag]for x in rows[3:]]
        assert sum(x['hold']for x in seg)==count
        assert all(x['hold']==x['early']+x['wrong_target']+x['held_target']for x in seg)
        ok=[x for x in seg if not x['missed'] and x['held_target']==x['hold'] and x['fixed']['signal']]
        assert len(ok)==sum(x['qualified']for x in seg)
        both=[x for x in seg if x['opened_from_target']]
        out[tag]={k:sum(x[k]for x in seg)for k in ['missed','lost','early','wrong_target','held_target',
            'next_frame_opens','grip_reversals','valid_stable','last_30_early']}
        out[tag].update(active=len(ok),reclosed=sum(x['real']['reclose']for x in ok),
            reclosed_fixed=sum(x['fixed']['reclose']for x in ok),
            any_release=len(both),any_reclosed=sum(x['real']['reclose']for x in both),
            early_runs=sum(x['last_30_early']>0 for x in seg),
            continuous=sum(x['held_target']==x['hold']for x in seg))
        if 'retry_close' in seg[0]:
            for k in ['retry_close','retry_open']:out[tag][k]=sum(x[k] is not None for x in seg)
    out['both']=sum(all(x[k]['valid_stable']for k in ['handle','cube'])for x in rows[3:])
    return out
summary={}
for mode in ['base','three','new','chain']:
    rows=read(root/(mode+'.json'))
    assert [x['total']for x in rows]==[x['n']for x in logs] and sum(x['pre']for x in rows)==990
    if mode!='chain':assert rows==read(prior/(mode+'.json'))
    block=summary[mode]=calc(rows)
    block['strict']=sum(all(x[k]['valid_stable'] and not x[k]['real']['reclose'] and
           not x[k]['last_30_early'] and not x[k]['grip_reversals'] for k in ('handle','cube'))for x in rows[3:])
    durations=[]
    for x in rows:
        a=[55]*x['total']
        for j,g in x['changes']:
            assert g in [5,30,55]
            a[j:]=[g]*(len(a)-j)
        assert sum(y!=55 for y in a[:x['pre']])==x['early']
        for i in range(x['pre']):
            if a[i]!=55 and (not i or a[i-1]==55):durations.append(0)
            if a[i]!=55:durations[-1]+=1
    block['early_bursts']=len(durations)
    block['single_window']=durations.count(1)
assert summary==read(root/'summary.json')
print('Verified')
timing=read(root/'timing.json')
for name in ('new','chain'):
    rows=read(root/(name+'.json'))
    events=timing[name]
    assert len(events)==7
    assert all(x['reclose']==rows[x['index']][x['object']]['real']['reclose'] for x in events)
    assert sum(x['reclose'] for x in events)==5
    assert all(not x['width_increased'] for x in events if x['reclose'])
    assert sum(x['early'] for x in rows[3:])==dict(new=36,chain=38)[name]
    assert sum(x['early'] for x in rows[:3])==dict(new=75,chain=55)[name]
assert [(x['index'],x['object'],x['reclose'])for x in timing['chain']]==[(x['index'],x['object'],x['reclose'])for x in timing['new']]
print('Verified timing')
