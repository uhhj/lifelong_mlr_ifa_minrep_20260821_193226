"""Compile reviewed source and recompute counts from the deployment evidence."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'evidence.json').read_bytes())
for n,h in d['scripts'].items():
    src=(p/n).read_bytes()
    compile(src,n,'exec')
    assert hashlib.sha256(src).hexdigest()==h,n
i,v,u,r=[d[k]for k in ['install','verified','ui','preview']]
assert i['total']==i['prior']+1==23 and i['previous_preserved'] and i['backup_verified']
assert v['profile']==u['selected']==i['key']==r['profile']
assert v['intent_target_mm']==[55,5,5,55] and v['retry_reference_mm']==15
assert all(abs(m-q)<.021 for m,q in zip(v['decoded_mm'],[55,5,55]))
assert u['shown'] and u['mode']=='idle' and u['options'][-1]['preview_enabled']
assert d['manual']['manual_reopened'] and d['manual']['tx_delta']==0
assert v['gripper_transition_differences']==0
assert len(v['windows'])==8 and sum(e['windows'] for e in v['windows'])==1478
assert len(v['field'])==4 and sum(e['steps'] for e in v['field'])==689
assert max(e['max_abs_rad'] for e in v['field']+v['windows'])<1e-5
for f in v['field']:
    assert f['goals'][0]==[1,55] and 5 in {w for _,w in f['goals']}
    assert all(w in [5,55] for _,w in f['goals'])
assert r['closed_as_preview'] and r['paired_contiguous'] and r['live_prediction']
assert r['verified_windows']==r['by_width']['55']==366 and r['wrist_blocks']==47
assert r['tx']==r['exec_events']==r['usb_position_writes']==r['missing_state_windows']==0
assert r['transport']['opcode']=='0x17' and r['binary']['close_mm']==5 and r['binary']['open_mm']==55
assert '0x0001010001000000' in r['status'][0]
print('PASS 1478 demo windows, 689 paired field steps, 366 read-only windows. Arm not ready.')
