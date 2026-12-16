"""Check all aggregate counts without private data or model access."""
import ast
import json
from collections import Counter
from pathlib import Path

folder=Path(__file__).resolve().parent
for file in ('audit.py','probe.py','cross.py','review.py'):
    ast.parse((folder/file).read_text(encoding='utf8'))
d=json.loads((folder/'summary.json').read_text(encoding='utf8'))
r=d['trials']
assert all([t['id'] for t in d[k]]==list(range(1,14)) for k in ('trials','observed','probe','cross','views'))
assert Counter(t['task'] for t in r)=={'B1':5,'I1':3,'B3':5}
assert Counter(t['stop'] for t in r)=={'width':2,'operator':11}
assert [t['id'] for t in r if t['stop']=='width']==[2,4]
assert sum(t['n'] for t in r)==d['n']==1898
assert sum(t['gaps_over50'] for t in r)==5
assert not any(t['skip_windows'] for t in r)
assert sum(t['arm_diff_frames'] for t in r)==383
assert [len(t['switches_s']) for t in r]==[1,1,1,1,1,0,0,0,3,0,0,3,0]
assert [t['id'] for t in d['observed'] if t['onsite_confirmation']]==[3,5,9,12]
assert Counter(t['outcome'] for t in d['observed'])==dict(empty_pull=1,case_contact=2,width_stop=2,no_close=6,lift_no_release=2)
assert all(t['min_raw']>=50 for t in r if t['phase']=='reach')
assert all(t['peak_raw_held']<50 and t['near_x_model_mm']>0 and t['near_x_cmd_mm']>0 for t in r if t['phase']=='release')
assert [t['pull_net'] for t in r[:5]]==[231.6,-5.6,-59,-34.8,-41.5]
assert all(t['close_z']>d['reference']['B3']['close_height_range'][1] for t in r[:5])
assert d['reference']['B3']['pull_pred_gt1']==130 and d['reference']['B3']['pull_sample_count']==172
assert sum(t['matched'] for t in d['probe'])==280
for t,p,c,v in zip(r,d['probe'],d['cross'],d['views']):
    assert p['matched']==p['n']==t['sample_n']
    assert all(c[k]==v[k] for k in ('n','field','donors','demo_both'))
    assert p['chosen']==p['by_width']==t.get('pull_model_gt1',0)
    if p['phase']!='pull':
        assert p['by_expectation']==p['mean_mass']==0
    assert c['n']==3*c['donors']
def tab(ids):
    group=[{**d['cross'][i-1],**d['views'][i-1]} for i in ids]
    return [sum(t[k] for t in group) for k in ('n','field','demo_top','demo_wrist','demo_state','demo_images','demo_both')]
assert tab([6,7,8,10,11,13])==[144,0,0,76,0,78,120]
assert tab([9])==[24,0,0,0,0,0,12]
assert tab([12])==[24,0,0,9,0,9,6]
assert tab([3,5])==[36,6,6,29,15,29,30]
print('OK | 13 trials | 1898 dispatched steps | 280 GPU windows | 282 input pairs per comparison')
