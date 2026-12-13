"""Independent aggregate audit. Python 3 standard library only."""
from pathlib import Path
from statistics import median
import json,hashlib
D=Path(__file__).resolve().parent
data=json.loads((D/'evidence.json').read_bytes())
s=data['selection']
t=s['test']
f=data['field']['results']
pick=s['lock']['pick']
assert data['verified'] and all(data['journal_unchanged'].values())
assert data['index']['split_counts']==dict(train=50,val=8,test=8)
assert sum(data['index']['sampled'])==16050*32
assert sum(data['index']['data']['windows_by_phase'])==data['index']['data']['eligible']
for name,h in data['hashes'].items():
    src=(D/'code'/name).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(src).hexdigest()==h, name
    compile(src,name,'exec')
for p in data['smoke']['probes']:
    assert p['passed'] and p['updates']==3 and p['ema_reload']

def key(item):
    z=item['summary']
    def rate(k):return z[k][0]/max(1,z[k][1])
    v=2*rate('reopen')+z['abs_align']/15+z['drift32']/30+z['handoff']/25
    for k,n in dict(direction=2,hold=3,pair=3,init=2,close=2,release=2).items():
        v+=n*(1-rate(k))
    assert abs(v-item['risk'])<1.e-6
    return item['risk'],z['drift32'],item['epoch']

for g in ['CMD','OBS']:
    h=data['training'][g]
    assert h['last']['updates']==16050 and h['last']['epoch']==50
    assert h['done']['augmentation']==data['smoke']['augmentation']
    assert h['done']['condition_hash']==data['smoke']['condition_hash']
    assert len(h['done']['hashes'])==len(s['validation'][g])==10
    selected=min(s['validation'][g],key=key)
    assert selected==s['lock']['selected'][g]
    assert selected['weight']==t[g]['weight']==h['done']['hashes']['ema_%03d.pt'%selected['epoch']]
    key(t[g])
assert pick==min(s['validation'],key=lambda g:key(s['lock']['selected'][g]))
assert data['field']['at']>=s['lock']['at']
for g,r in t.items():
    assert r['at']>=s['lock']['at']
    rows=data['episodes'][g]
    assert len(set(v['rank'] for v in rows))==8
    assert [v['rank'] for v in rows]==[v['rank'] for v in data['episodes']['CMD']]
    m=r['summary']
    for k,v in m.items():
        if isinstance(v,list):
            assert [sum(x[k][i] for x in rows) for i in (0,1)]==v
        elif k.endswith('_n'):
            assert sum(x[k] for x in rows)==v
        elif v is not None:
            assert abs(median([x[k] for x in rows if x[k] is not None])-v)<1.e-5
    field=f[g][0]
    flags=[b['closed'] and b['d8']>5 for b in field['onset']]
    assert len(flags)==11
    assert sum(flags)==field['compared']['hits'] and sum(a and b for a,b in zip(flags,flags[1:]))==field['compared']['pairs']
    if g in ['CMD','OBS','splice']:
        assert field['transfer']['index']==96
        for x,y in zip(f[g],f['J35']):
            assert x['side6']==y['side6'] and x['first']==y['first']
            if y['first'] is None:assert x['post_blocks']==0
    print(g,r['epoch'],m['direction'],m['abs_align'],m['drift32'],m['hold'],m['pair'],field['reopen'],field['compared']['pairs'])
print('Validation selection:',pick,t[pick]['epoch'])
for k in ['drift32','lateral32','angle32','arm8']:
    fewer=sum(x[k]<y[k] for x,y in zip(data['episodes']['OBS'],data['episodes']['CMD']))
    print('OBS lower',k,fewer,'of 8')

extra=data['posthoc']
assert extra['at']>=data['at']
for k in ['CMD','OBS']:
    assert len(extra['log'][k])==10
    assert not any(a['after']['pairs'] for a in extra['log'][k])
    assert extra['log'][k][6]['after']==f[k][0]['compared']
assert all(v['first'] is None and v['post_blocks']==0 for k in ['CMD','OBS','splice'] for v in f[k][1:])
print('OK: 20 post-selection replays and three non-transfer records.')
