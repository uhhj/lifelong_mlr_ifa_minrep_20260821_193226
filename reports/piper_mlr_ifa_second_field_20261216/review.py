"""Offline check of derived trial and paired-input evidence. No raw data required."""
from pathlib import Path
from collections import Counter
import json

here=Path(__file__).resolve().parent
for script in here.glob("*.py"):
    compile(script.read_bytes(),str(script),"exec")
def read(file):
    return json.loads((here/file).read_bytes())
d=read('summary.json')
tests=read('probes.json')
logs={t['id']:t for t in d['trials']}
assert sorted(logs)==list(range(1,14))
assert len({t['sha256'] for t in logs.values()})==13
assert sum(t['frames'] for t in logs.values())==1937
assert sum(t['ended_by_operator'] for t in logs.values())==12
assert all(t['stop_ack'] and t['max_history_gap_ms']<35 for t in logs.values())
assert [i for i,t in logs.items() if t['max_send_gap_ms']>45]==[3]
counts=Counter((t['task'],t['epoch']) for t in logs.values())
assert counts=={('B1',31):2,('I1',31):2,('B3',4):1,('B3',7):1,('B3',100):4,('B3',10):3}
assert all(logs[j]['min_prediction']>50 and len(logs[j]['write_s_mm'])==1 for j in (1,2))
assert all(t['start']['n']==50 for t in d['train'].values())
assert [d['train'][k]['close']['n'] for k in ('B1','I1','B3')]==[43,49,40]
assert [d['train'][k]['crosses_at_open'] for k in ('B1','I1')]==[10,39]
assert all(t['final_close_xyz'][0]>d['train']['I1']['close']['percentiles'][-1][0] for t in (logs[3],logs[4]))
assert d['reference']['B3']['n']==6 and d['reference']['B3']['stats'][1][3]==13.75
early=[i for i,t in logs.items() if t['first_mm'][-1]==5]
assert early==[6,8,10,13]
for i in early:
    t=logs[i]
    q,p,s=t['first_mm']
    assert q<p<50 and len(t['write_s_mm'])==1 and t['below10_s']<.61
for i in (7,9,11,12):
    t=logs[i]
    assert t['final_close_xyz'][2]>d['train']['B3']['close']['percentiles'][3][2]
    if i in (7,9):
        assert max(max(v) for v in t['overhead']['max_xy_px'])<=1
        assert min(t['overhead']['min_score'])>.96
        assert t['min_width']>30 and t['end_width']>t['min_width'] and t['end_current_ma'] < -1000
        assert t['steps_inward']==t['n']==15 and t['mean_out_send']<0
        assert t['net_from_final_close_xyz'][1]>30
    else:
        assert t['net_from_final_close_xyz'][1]<-260 and t['end_width']<5.1
w=logs[9]['write_s_mm']
assert [a[1] for a in w]==[55,5,55,5] and abs(w[2][0]-w[1][0]-.0663)<.0002
first=[]
same=[]
for probe in tests['drawer']:
    assert len(probe['first'])==9
    first.extend(probe['first'])
    for f in probe['first']:
        if f['same']:
            same.append(f['id'])
            assert f['widths'][0]==logs[f['id']]['first_mm'][1]
    for f in probe['post']:
        if f['same']:
            assert logs[f['id']]['mean_out_goal']==f['observed']['out_mean']
        if f['id'] in (7,9):
            assert f['n']==15
            for key in ('constant','observed'):
                assert f[key]['closed']==15 and f[key]['pull']==0 and f[key]['out_mean']<0
assert sorted(same)==list(range(5,14))
assert [sum(r['widths'][k]<50 for r in first) for k in range(1,5)]==[36,1,0,0]
blocks=tests['blocks']
assert [b['results'][1]['n_close'] for b in blocks[:2]]==[8,0]
assert sum(b['n'] for b in blocks)==192
print('PASS: 13 runs, 1937 executed steps, 150 training references, 36 paired starts, 192 block windows')
