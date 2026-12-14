"""Verify width comparison and timing evidence without hardware or model files."""
from pathlib import Path
from statistics import median
import hashlib,json

root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
for name,h in d['code'].items():
    body=(root/name).read_bytes()
    assert hashlib.sha256(body).hexdigest()==h
    compile(body,name,'exec')
old=d['runs'][:5]
new=d['runs'][5:]
assert len(old)==5 and len(new)==6 and all(x['end']['stop'] for x in old+new)
assert sum(r['steps'] for r in old)==998 and sum(r['steps'] for r in new)==829
for group,width in [(old,70),(new,55)]:
    assert all(r['opening']==width for r in group)
    usable=[r for r in group if r['approach_close']]
    assert len(usable)==4
    assert all(abs(r['width']-width)<.3 for r in usable)
    assert all(abs(r['at400']['time']-r['at_s']-.4)<.021 for r in usable)
    near=[r['no'] for r in usable if abs(r['at400']['width']-width)<=2 and abs(r['at400']['current'])>=1000]
    assert near==([2,4] if width==70 else [])
    reached=[r['no'] for r in usable if abs(r['at400']['width']-30)<=3]
    assert reached==([] if width==70 else [1,2,4,6])
    print('open',width,'matched',len(usable),'stalled',near,'median width at 400ms',round(median(r['at400']['width'] for r in usable),3))
assert old[3]['at400']['target']==70 and old[3]['writes'][-1][0:3]==[97,3.202,30]
assert all(0<=r['end']['last_query_mm']<=90 and '越界' not in r['end']['reason'] and '超出' not in r['end']['reason'] for r in new)
s=d['supplement']
assert s['demo']['1.135']['count']==48 and s['demo']['1.135']['outward_gt10']==45
assert s['demo']['0.367']['count']==49 and s['demo']['0.367']['outward_gt10']==1
for n,role in [(3,'wrist'),(4,'external'),(5,'wrist'),(6,'wrist')]:
    e=new[n-1]['end']
    assert e['last_history']==1 and '中断' in e['reason']
    for k in ['external','wrist']:
        cs=e[k]['counters']
        step=2 if k==role else 1
        assert all(b[1]-a[1]==b[2]-a[2]==step for a,b in zip(cs,cs[1:]))
        cam=s['runs'][n-1]['cam'][k]
        assert len(cam['jump'])==int(k==role) and not cam['missing_metadata']
a=new[3]['narrow']
assert a['observed']==1.135 and a['net'][0]==-20.84
assert [x[1] for x in a['blocks']]==[-9.09,-7.08,-5.17]
assert all(x[1]==x[2] for x in a['blocks'])
assert new[5]['narrow']['observed']==.367
assert new[2]['post']==9 and new[2]['first_stage']=='HOLD'
assert new[0]['narrow']['net']==[19.94,11.09,-23.95]
assert d['onsite']['handle_contact_only_55']==[4,6]
for rep in d['replay']:
    assert rep['max_error_rad']<1e-5
    if rep['trial']==3:
        assert all(v[2]=='HOLD' for v in rep['blocks'][0]['query'].values())
        continue
    observed=new[rep['trial']-1]['narrow']['blocks']
    complete=[x for x in rep['blocks'] if x['fully_sent']]
    assert len(observed)==len(complete)
    for raw,replay in zip(observed,complete):
        assert replay['step']==raw[0] and abs(replay['query']['recorded'][0]-raw[1])<.01
    for key in ['recorded','18.0','13.7']:
        vec=[x['query'][key] for x in complete]
        assert all(v[0]<5 and v[1]==8 for v in vec)
        if rep['trial']==4:assert all(v[0]<0 for v in vec)
        if rep['trial']==1:assert len(vec)==42
print('55 mm post-close directions, camera counters and unchanged-input replay verified')
