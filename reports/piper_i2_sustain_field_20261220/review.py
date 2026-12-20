"""Read-only checks from aggregate evidence only. Neither robot access nor model files required."""
from pathlib import Path
import json,hashlib
from statistics import median
from math import dist
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
e=read(D/'evidence.json')
assert __debug__
for f,h in read(D/'manifest.json').items():
    assert Path(f).name==f and sha(D/f)==h
    if f.endswith('.py'):compile((D/f).read_text(encoding='utf-8'),f,'exec')
prior=read(D.parent/'piper_i2_sustain_console_20261220'/'evidence.json')
cfg=e['metadata']
assert cfg['model']==prior['model'] and cfg['jaw']==prior['a23']
assert cfg['mm']==prior['mm'] and cfg['step']==prior['step'] and cfg['hardware_commands']==cfg['deployment_changes']==0
a,b,*old=e['cases']
assert [x['log']for x in old]==[x['hash']for x in prior['registered']['windows']]
assert [x['inputs']for x in old]==[x['inputs']for x in prior['registered']['windows']]
assert a['n']==201 and b['n']==128 and a['first_close']==106 and b['first_close']==None
assert e['maxerr']==[0,0] and e['control']==0 and all(e['trunk'].values())
assert a['issued_mm']==[55,5,55,5] and b['issued_mm']==[55]
assert [p['goal']for p in a['events']]==a['issued_mm']
assert abs(dist(a['start_xyz'],b['start_xyz'])-e['start_gap_mm'])<.0001
assert abs(max(map(abs,e['delta_deg']))-.072)<1.e-5
assert all(g['stop_feedback']and g['track_reductions']==0 and g['max_abs_tracking_deg']<1.27 for g in [a,b])
for g in (a,b):
    for k in g['camera']:
        assert k['n']==k['unique']==k['max']-k['min']+1==k['meta']['ok']==g['n']+7
        assert k['nonconsecutive']==0
assert max(a['constrained'])<60 and max(b['constrained'])<60
ys=[x['at_close_or_stop_xyz'][1] for x in old]
assert round(ys[-1]-a['at_close_or_stop_xyz'][1],1)==52.1
assert round(ys[-1]-a['highest_forward'],1)==42.2
assert round(min(ys[:5]),1)==195.7 and round(max(ys[:5]),1)==210.4
assert all(g['n']==g['stop_exclusive']-g['first'] for g in e['motions'])
keys=['steady','rail','aligned','sustain']
def metrics(num,first,part):
    r,=[v for v in e['motions']if v['case']==num and v['first']==first]
    return [round(r[k][part][1],2)for k in keys]
assert metrics(0,90,'raw')==[4.55,1.76,1.73,1.7] and metrics(0,90,'limited')==[3.5,1.14,1.11,1.07]
assert metrics(1,106,'limited')==[4.52,.86,.37,.29] and metrics(1,106,'raw')==[5.95,1.07,.57,.50]
for block in e['sensitivity']['joints']:
    change={x['key']:x['changes']for x in block['cases']}
    assert change['none']==change['7']==[[90,55],[106,5]] and change['123456']==[[90,55]]
for block in e['sensitivity']['cams']:
    assert block['depth_error_mm'][2]<.86 and block['windows']==17
    assert all(v['changes']==[[90,55]] for v in block['cases'] if 'Q'in v['key'])
assert e['bus']['comms_during']==[0,0] and e['bus']['errors']==0
assert all(84<z['duration_ms']<86 and z['frames']==17 for z in e['bus']['events'])
mid=median([v[-1]for v in e['views']['gap']])
v={(d['case'],d['idx']):d['rod_px']for d in e['views']['rod']}
assert mid==354.5 and [mid-v[k]for k in [(0,106),(1,127),(7,126)]]==[96.,150.,22.]
assert len(e['matched_start'])==8 and e['views']['relative']['1']['wrist_bar'][:2]==[-38,17]
print('PASS',a['n']+b['n'],'windows',len(old),'references','gap',round(ys[-1]-a['at_close_or_stop_xyz'][1],2),'mm; no actuation')
