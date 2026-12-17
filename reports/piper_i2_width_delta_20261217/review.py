"""Recompute comparisons from summaries without private inputs or model weights."""
from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent
audit=json.loads((base/'verification.json').read_bytes())
for k,v in audit['code'].items():
    assert hashlib.sha256((base/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==v
logs=audit['manifest']['logs']
assert len(logs)==5 and all(z['checks']['15']['direct_max']==0 for z in logs)
assert sum(z['checks']['15']['direct_n'] for z in logs)==194
for e in ['7','15']:
    data=json.loads((base/f'E{e}.json').read_bytes())
    assert len(data)==8 and all(d['ties']==0 for d in data)
    for method in ['absolute','delta']:
        sel=[d[method] for d in data]
        assert sum(d['approach_n'] for d in sel)==990
        assert sum(d['after']['opens'] for d in sel[:2])==0
        print(e,method,'early closing requests',sum(x['approach_close'] for x in sel))
        for tag in ['handle','cube']:
            obs=[d[tag] for d in sel[3:]]
            early=sum(t['hold']['opens']for t in obs)
            n=sum(t['hold']['n'] for t in obs)
            lead=sum(t['fixed_before_rise']>0 for t in obs)
            late=sum(t['frozen']['opens']>0 for t in obs)
            assert n==(334 if tag=='handle' else 480)
            assert all(t['core']['opens']==0 and t['tied_fixed']==0 for t in obs)
            assert all(t['frozen']['opens']==sum(b-a+1 for a,b in t['frozen']['spans'])for t in obs)
            if tag=='cube':
                assert early==lead==0
                assert late==(5 if method=='delta' else int(e=='15'))
            else:
                assert early==(4 if e=='7' and method=='delta' else 0)
                assert lead==((5 if e=='7' else 2) if method=='delta' else 0)
                assert late==(5 if method=='delta' else 0)
            print(tag,'early, hold n, before rise, within 45 frames',early,n,lead,late)
    for k in range(4):
        assert all(row[1][k][2]<0 for row in audit['rise'][e])
print('Checked all 4 comparisons.')
