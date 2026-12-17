"""Fixed-index open-loop comparison. No hardware and no changes to policy profiles."""
import json
from pathlib import Path
import numpy as np
z=np.load('widths_private.npz')
def count(x):return int(np.count_nonzero(x))
def r(x):return round(float(x),3)
def longest(x):return int(np.diff(np.flatnonzero(np.r_[True,~x,True])).max()-1)
def signs(d):
    # A zero increment preserves the previous intent. The initial target is open.
    ix=np.maximum.accumulate(np.where(d!=0,np.arange(len(d))+1,0))
    return np.r_[True,d>0][ix]
def stat(x):
    return dict(n=len(x),opens=count(x),longest=longest(x),first=int(x.argmax()) if x.any()else None,
                edges=count(np.diff(x)),last=bool(x[-1]))
def trial(i,e):
    q=z[f'q{i}'];g=z[f'g{i}'];t=z[f't{i}']
    w=z[f'w{e}_{i}']
    q=q[:len(w)].astype(np.float32).astype(float)
    delta=w-q
    k=int(np.flatnonzero(g==5)[0])
    out=dict(ties=count(delta==0),n=len(w))
    for method,opened in [('absolute',w>=50),('delta',signs(delta))]:
        x=out[method]=dict(approach_close=count(~opened[:k]),approach_n=k,
          approach_switch=count(np.diff(opened[:k])),start_open=bool(opened[0]))
        if i<3:
            if i<2:
                x.update(after=stat(opened[k+18:k+48]),tail=stat(opened[k+18:]))
            continue
        k1,r1,k2,r2,k3=map(int,(np.flatnonzero(np.diff(g))+1)[:5])
        for tag,close,ready,j in [('handle',k1,k1+18,r1),('cube',k2,k2+15,r2)]:
            fixed=z[f'f{e}_{i}_{j}']
            diff=fixed-q[j]
            frozen=(fixed>=50 if method=='absolute' else signs(np.r_[delta[:j],diff])[j:])
            hold=opened[ready:j]
            pos=np.flatnonzero(hold)
            starts=np.flatnonzero(hold&~opened[ready-1:j-1])+ready
            future=opened[j:j+45]
            rise=np.flatnonzero(q[j:j+45]-q[j]>=1.)
            when=int(rise[0]) if len(rise) else 45
            history_close=opened[close:ready]
            lost=np.any(history_close & (np.cumsum(~history_close)>0))
            y=x[tag]=dict(close=close,edge=j,base=r(q[j]),grip_closing=stat(opened[close:ready]),
                hold=stat(hold),core=stat(opened[ready:min(ready+60,j)] if tag=='handle' else hold),
                lead_s=r(t[ready+pos[0]]-t[j])if len(pos)else None,early_edges=starts.tolist(),
                actual=stat(future),frozen=stat(frozen),peak_mm=r(fixed.max()),peak_delta=r(diff.max()),
                rise=when,raw_before_rise=count(future[:when]),fixed_before_rise=count(frozen[:when]),
                reopened_while_closing=bool(lost),max_hold_delta=r(delta[ready:j].max()),
                actual_before_peak=r(delta[j:j+max(1,when)].max()),
                first_in_close=int((~history_close).argmax()) if (~history_close).any() else None,
                tied_fixed=count(diff==0),full_switch=count(np.diff(opened[close:j+45])))
            for key in ['actual','frozen']:
                sr=y[key];index=sr['first']
                sr['delay']=r(t[j+index]-t[j]) if index is not None else None
                sr['spans']=[[int(u),int(v)-1] for u,v in
                   np.flatnonzero(np.diff(np.r_[False,(future if key=='actual' else frozen),False])).reshape(-1,2)]
    return out
rep={str(e):[trial(i,e) for i in range(8)]for e in [7,15]}
print(json.dumps(rep,allow_nan=False))
