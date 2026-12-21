"""Recompute public summary and verify reviewed code, no weights or hardware required."""
import json,hashlib,math
from pathlib import Path
base=Path(__file__).resolve().parent
def load(k):return json.loads((base/(k+'.json')).read_bytes())
m=load('manifest')
assert m['config']==['pika_usb17',5,30,55,60]
for k,v in m['sources'].items():assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v
assert [m['splits'][x]['episodes']for x in ('train','val','test')]==[50,8,8]
results=load('results');benchmark=load('integrated')
for letter,rows in results['groups'].items():
    assert len(rows)==7 and sum(r['n']for r in rows)==2868
    assert all(r['n']==v['n'] and r['bounded']for r,v in zip(rows,m['input']))
    assert all(r['changes'][0][2]==55 and all(g in [5,30,55] for _,_,g in r['changes'])for r in rows)
    speed=[v for v in benchmark if v['letter']==letter]
    assert len(speed)==7
    n=sum(v['count']for v in speed)
    rate=1000*n/sum(v['count']*v['mean']for v in speed)
    assert n==831 and abs(rate-results['paired'][letter]['hz'])<1e-6
    print(letter,round(rate,3),'Hz on consecutive pairs')
A,B,C=[results['groups'][k]for k in 'ABC']
assert all(r['max_delta_vs_recorded_rad']<2e-6 and r['jaw_changes_vs_recorded']==0 for r in B)
assert C[2]['changes']==B[2]['changes'] and C[2]['max_after_pick_vs_record_rad']<2e-6
assert C[3]['open_post_miss']==17 and C[3]['post_miss_z_mm']>0
assert all(len(g[i]['changes'])==1 for g in [A,B,C]for i in [4,5])
assert m['independent_proxy']['test5C']['median']<0 and m['independent_proxy']['test6C']['median']>0
motor=load('motor')
assert all(motor['sync'][i]['motor']['trigger']<0 for i in (0,6))
wire=load('transport')
assert wire['hardware_writes']==0 and len(wire['socket']['ok'])==6
assert wire['actual']['terminal_short'] and not wire['actual']['recovered_ms'] and wire['injected']['recovered_ms']
print('PASS 8604 decisions and telemetry. No claim of hardware recovery.')
