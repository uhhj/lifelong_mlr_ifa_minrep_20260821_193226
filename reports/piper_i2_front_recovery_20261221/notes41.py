"""Local bridge from the preceding read-only review. Pass in decoded motor data keyed by
episode and event rows from its can_capture.py and extract.py. Only indices enter evaluation."""
from bisect import bisect_right
def summarize(episodes,frames,details,release):
    dest={}
    for i,s in enumerate(episodes[:12],1):
        k=str(i);v=frames[k]['0x255'];times=[r[0]for r in v]
        query=[(b['mono_ns']-s['start']['mono_ns'])*1.e-3 for b in s['rows']]
        ix=[bisect_right(times,t)-1 for t in query]
        assert min(ix)>=0
        lag=[(a-times[j])*.001 for j,a in zip(ix,query)]
        hot=[a for a,j in enumerate(ix)if abs(v[j][2])>=10000]
        z=details[k];r=release.get(k,{})
        dest[k]=dict(n=len(ix),hot=hot,max_lag_ms=round(max(lag),3),peak_ma=max(abs(v[j][2])for j in ix),
          down=z['pred_down'],sent=z['cmd_down'],last=z['window_n'],secs=z['seconds_high'],
          free=r.get('free',-1),open=r.get('request',-1),up=r.get('first_up_request',-1))
    return dest
