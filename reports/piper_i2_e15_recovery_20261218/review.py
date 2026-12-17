"""Verify model selection, archived comparisons and tabulated totals."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
prior=root.parent/'piper_i2_e15_ternary_20261218'
v=read(root/'verification.json')
for name,digest in v['sources'].items():
    assert hashlib.sha256((root/name).read_text().encode()).hexdigest()==digest
s=v['selection']
assert v['base']==s['base'] and v['model']==s['sha256']==v['files']['recovery.pt']
assert v['phase'] and v['station_unchanged'] and v['files']['selection.json']==v['field']['selection']
assert all(sum(s['protocol'][k])==30*81*256 for k in ['draws','groups'])
assert len(s['curve'])==30 and max(s['curve'],key=lambda r:r['score'])==s['best']
assert s['best']['epoch']==14
for x in s['curve']+[v['test']['new'],v['test']['old']]:
    scores=[]
    for k,(a,b) in x['counts'].items():
        assert math.isclose(a/b,x[k])
        scores.append(a/b)
    f1=2*x['hits']/(x['actual']+x['expected'])
    assert math.isclose(f1,x['event_f1']) and math.isclose((sum(scores)+f1)/8,x['score'])
logs=v['field']['rows']
assert len(logs)==8 and sum(x['n']for x in logs)==3913
assert sum(x['n']for x in logs if 'arm_tip_error_mm'in x)==1200
assert all(err==0 for x in logs for key,err in x.items()if 'error'in key)
old=read(prior/'verification.json')
assert v['base']==old['base'] and v['old']==old['model']
assert [x['sha256']for x in logs]==[x['sha256']for x in old['field']['rows']]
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
for mode in ['base','full','combo','three','new']:
    rows=read(root/(mode+'.json'))
    assert [x['total']for x in rows]==[x['n']for x in logs] and sum(x['pre']for x in rows)==990
    if mode!='new':
        for row,b in zip(rows,read(prior/(mode+'.json'))):
            for k,val in b.items():
                if isinstance(val,dict):assert all(row[k][j]==y for j,y in val.items())
                else:assert row[k]==val
    summary[mode]=calc(rows)
    print(mode,summary[mode]['early_frames'],summary[mode]['both'])
assert summary==read(root/'summary.json')
print('Verified')
diag=read(root/'diagnostic.json')
assert len(diag)==8 and [sum(x['approach'][j]for x in diag)for j in range(3)]==[2,30,1]
reversals=[a[k]for a in diag for k in ('handle','cube')if a.get(k)]
assert len(reversals)==5 and all(x['if_already_closed']==1 for x in reversals)
assert [x['target']for x in reversals]==[30,5,5,5,30]
print('Verified diagnostics')
