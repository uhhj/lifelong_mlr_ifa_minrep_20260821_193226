"""Pair the width and binary heads on identical recorded inputs."""
import numpy as np,json
from pathlib import Path
z=np.load('field_private.npz')
def count(a):return int(np.count_nonzero(a))
def longest(a):return int(np.diff(np.flatnonzero(np.r_[True,~a,True])).max()-1)
def delay(a,t,j):return round(float(t[j+int(a.argmax())]-t[j]),3) if a.any() else None
def spans(mask):return [[int(a),int(b-1)] for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)]
def trial(m,i):
    t=z[f't{i}'];q=z[f'q{i}'];g=z[f'g{i}']
    threshold=50 if m=='base' else .5
    op=z[f'{m}{i}']>=threshold
    k=int(np.flatnonzero(g==5)[0])
    a=dict(early_ranges=spans(~op[:k]),early_longest=longest(~op[:k]),pre=k,early=count(~op[:k]),switch=count(np.diff(op[:k])),n=len(t),
           first_close=round(float(t[(~op).argmax()]-t[k]),3) if (~op).any()else None)
    if i<3:
        if i<2:
            a['contact']=count(op[k+18:k+48])
            a['tail']=count(op[k+18:])
            a['tail_n']=len(op[k+18:])
        return a
    k1,r1,k2,r2,k3=map(int,(np.flatnonzero(np.diff(g))+1)[:5])
    for tag,c,b,j in [('handle',k1,k1+18,r1),('cube',k2,k2+15,r2)]:
        frozen=(z[f'base_fixed{i}_{j}'] if m=='base' else z[f'{m}_fixed{i}'][j:j+45])>=threshold
        real=op[j:j+45]
        hold=op[b:j]
        prev=op[j-1]
        rise=np.flatnonzero(q[j:j+45]-q[j]>=1)
        n=int(rise[0]) if len(rise)else 45
        early=round(float(t[b+hold.argmax()]-t[j]),3)if hold.any()else None
        # Count new open edges separately from open levels carried in from an early release.
        edges=frozen & ~np.r_[prev,frozen[:-1]]
        sens=[]
        for mm in [.25,.5,1.,2.]:
            ix=np.flatnonzero(q[j:j+45]-q[j]>=mm)
            stop=int(ix[0])if len(ix)else 45
            sens.append(count(edges[:stop]))
        a[tag]=dict(hold_n=len(hold),early=count(hold),lead_s=early,pre_open=bool(prev),
            early_switch=count(np.diff(hold)),fixed_flips=count(np.diff(frozen)),
            actual_flips=count(np.diff(real)),hold_peak=round(float(z[f'{m}{i}'][b:j].max()),4),
            core=count(hold[:60] if tag=='handle' else hold),hold_spans=spans(hold),
            first_close=delay(~op[c:b],t,c),close_n=count(~op[c:b]),
            rise=n,rise_s=round(float(t[j+n]-t[j]),3)if n<45 else None,
            actual=spans(real),actual_delay=delay(real,t,j),actual_before=count(real[:n]),
            fixed=spans(frozen),fixed_delay=delay(frozen,t,j),fixed_longest=longest(frozen),
            before=count(frozen[:n]),before_run=longest(frozen[:n]),before_new=count(edges[:n]),
            before_new_sensitivity=sens,no_early_and_new=bool(not hold.any() and edges[:n].any()),
            open_to_end=bool(frozen.any() and frozen[frozen.argmax():].all()))
    return a
n=len(json.loads(Path('field_manifest.json').read_bytes())['rows'])
print(json.dumps({m:[trial(m,i)for i in range(n)]for m in ['base','full','no_width']},allow_nan=False))
