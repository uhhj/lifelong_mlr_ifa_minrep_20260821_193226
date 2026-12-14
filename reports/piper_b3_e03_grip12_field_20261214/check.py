"""Check seven anonymized outcome summaries and cross-check both releases."""
import json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def get(p):return json.loads((here/p).read_bytes())
d=get('evidence.json')
for f,h in d['script_hashes'].items():
    payload=(here/f).read_bytes().replace(b'\r\n',b'\n')
    compile(payload,f,'exec')
    assert hashlib.sha256(payload).hexdigest()==h
versions=[get('../piper_b3_e03_%d_55_console_20261214/evidence.json'%mm) for mm in [15,12]]
assert versions[0]['installed']['sha256']==versions[1]['installed']['sha256']
for v in versions:
    assert d['sources']['runner.py']==v['replay']['runner_sha256']
    assert d['sources']['b3_state5_policy.py']==v['replay']['predictor_sha256']
s=d['series']
assert [g['mm'] for g in s]==[15]*4+[12]*3
assert [sum(g['steps'] for g in group) for group in [s[:4],s[4:]]]==[963,475]
assert all(g['log_sha256']==v['log_sha'] and g['changes']==[[i,15 if w==12 else 55] for i,w in v['changes']] for g,v in zip(s,versions[1]['latest_four']))
assert all(not g['missing'] and not g['recovery'] and not any(g['jumps'].values()) for g in s)
assert [i for i,g in enumerate(s) if g['can_error']]==[3,5]==[i for i,g in enumerate(s) if not g['stop_feedback']]
for g in s:
    assert sum(g['commands'].values())==g['steps']
    assert g['initial'][5][1]==0
    for x in g['shots']:
        if 'net' in x:
            end=x['open'] or g['last']
            assert abs(end[4][0]-x['tight'][4][0]-x['net'][0])<.02
assert [g['last'][5][1] for g in s]==[0,0,50,0,0,0,9]
assert [g['started'] for g in s if len(g['stages'])>2]==['15:19:47']
g=s[2]
assert g['stages']==[[1,'J35'],[73,'post'],[131,'J35'],[178,'post']]
assert g['timing']['cameras']=={'wrist':[11,10,1],'external':[11,10,1]}
u,v=g['timing']['detail']
assert u['step']==130 and u['post_prediction_ms']==356.096 and v['step']==131
assert v['reason']=='window_changed' and v['same_execution'] and v['window_overlap']==0 and u['history']==48 and v['history']==0
assert g['changes']==[[1,55],[66,15],[113,55],[170,15],[237,55]]
assert g['shots'][1]['net'][0]==119.83 and g['shots'][0]['net'][0]==57.54
assert g['shots'][1]['low'][2]==5.323 and g['shots'][1]['peak_abs_ma']==1176
assert s[4]['shots'][0]['min_width_at_send']==14.672
assert s[5]['shots'][0]['open'][0]==109 and s[5]['shots'][0]['net'][0]==45.43
tr={z[0]:z for z in s[6]['trace']}
assert [tr[j][3] for j in [102,103]]==[-450,-4]
assert tr[103][8]==tr[112][8]=='HOLD' and tr[113][8]=='RELEASE'
assert tr[113][1]-tr[103][1]>.33 and tr[113][4][0]-tr[103][4][0]>32
assert all(y['n']==44 for y in d['reference'].values())
assert d['reference']['5']['percentiles'][1][0]==.63
print('PASS | 7 executions, 1438 steps | 44 matched demonstrations | reset 131 | slip precedes release')
