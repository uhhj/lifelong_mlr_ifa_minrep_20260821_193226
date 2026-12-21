"""Training reference statistics. No model updates, no copying episodes."""
from p4 import banks,items,edges,fk,sha,C
import numpy as np,json
def measure(sp='train'):
    a=banks()
    out=[]
    for e in items(sp):
        ci,oi,pi,li,ri=edges(a,e)
        t=(a['stamps_ns'][e['start']:e['stop']]-a['stamps_ns'][li])*1e-9
        x=fk(a['state'][e['start']:e['stop'],:6])[0]
        w=a['state'][e['start']:e['stop'],6]
        c,o,p,l,r=np.array([ci,oi,pi,li,ri])-e['start']
        j=next((j for j in range(p+1,r)if w[j]>=50 and j>=l),None)
        i=np.argmin(np.abs(t-.50))
        out.append(dict(open_seconds=t[r],latch_possible=j!=None,hold=t[l]-t[p],pull=t[o]-t[c],pick=t[p]-t[o],
                     x=x[l],clear=x[j]if j is not None else x[r],pull_end=x[o],grasp=x[p],start=x[c],
                     rel=x[l]-x[o],start_delta=x[l]-x[c],post500=x[i]-x[l],post=x[r]-x[l],
                     q50=t[j] if j!=None else np.nan,at_release=w[l],before_close=w[r]))
    assert len(out)==50
    def stats(v):
        v=np.asarray(v)
        return np.nanpercentile(v,[0,10,25,50,75,90,100],axis=0).round(4).tolist()
    ranges={k:stats([v[k]for v in out])for k in out[0] if k!='latch_possible'}
    return dict(rows=len(out),lower_gap_count=sum(not v['latch_possible']for v in out),pct=[0,10,25,50,75,90,100],ranges=ranges,
                hashes={k:sha(C/k) for k in ('metadata.json','command.npy','state.npy','gripper_valid.npy','stamps_ns.npy')})
print(json.dumps(measure(),allow_nan=False))
