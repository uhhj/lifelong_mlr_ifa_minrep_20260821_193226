from pathlib import Path
import json,hashlib,math
d=Path(__file__).resolve().parent
assert hashlib.sha256((d/'close_alignment.py').read_bytes()).hexdigest()=='b3a5cd114b9b65804386edaba96472c3e67d6e9d8c550f5ed6a11f550ade6650'
compile((d/'close_alignment.py').read_text('utf8'),'close_alignment.py','exec')
data=json.loads((d/'alignment.json').read_bytes())
earlier=d.parent/'piper_mlr_ifa_p0_replay_20261216'/'evidence.json'
rows=json.loads(earlier.read_bytes())['trials']
assert [data['reference'][t]['n'] for t in ('B1','I1','B3')]==[43,49,40]
assert len(rows)==len(data['records'])==13
for r,v in zip(rows,data['records']):
    assert r['id']==v['trial'] and r['checkpoint']==v['task']+'_'+str(v['epoch'])
    for k,s in [('original',r['base']),('continuous',r['aligned']['continuous']),('matched',r['aligned'])]:
        t=v[k]
        if s['first'] is None:
            assert t is None
            continue
        assert s['first']==t['s']
        low,_,_,_,high=data['reference'][v['task']]['xyz']
        floor=math.sqrt(sum(max(0,a-x,x-b)**2 for a,x,b in zip(low,t['xyz_mm'],high)))
        assert floor<=t['nearest_mm']+.03
    if v['trial'] in (3,4):
        print(v['trial'],'X above max (mm)',round(v['matched']['xyz_mm'][0]-high[0],2))
assert sum(v['matched'] is None for v in data['records'])==4
print('13 trial ids and first close timings agree with the replay.')
