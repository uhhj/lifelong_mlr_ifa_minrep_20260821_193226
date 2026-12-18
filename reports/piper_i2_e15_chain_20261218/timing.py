"""Read-only post-release timing using original logged inputs and grip feedback."""
import numpy as np,json
from pathlib import Path
report=json.loads(Path('comparison.json').read_bytes())
z=np.load('field_private.npz')
out={}
for mode in ('new','chain'):
    events=[]
    for i,r in enumerate(report[mode][3:],3):
        g=z[f'g{i}'];t=z[f't{i}'];q=z[f'q{i}']
        goals=np.full(len(g),55)
        for j,target in r['changes']:goals[j:]=target
        u,v,x,y,b=(np.flatnonzero(np.diff(g))+1)[:5]
        for tag,j,end in [('handle',v,x),('cube',y,b)]:
            if not r[tag]['qualified']:continue
            end=min(j+45,end)
            a=j+np.flatnonzero(goals[j:end]==55)[0]
            k=np.flatnonzero(goals[a:end]!=55)
            assert bool(len(k))==r[tag]['real']['reclose']
            e=dict(index=i,object=tag,open_ms=int(round((t[a]-t[j])*1000)),reclose=bool(len(k)))
            if len(k):
                h=a+k[0]
                end2=np.flatnonzero(goals[h:end]==55)
                e.update(delay_ms=int(round((t[h]-t[a])*1000)),target=int(goals[h]),
                    width_delta_mm=round(float(q[h]-q[j]),2),
                    width_increased=bool(np.any(q[j:h+1]-q[j]>=1)),
                    run_windows=int(end2[0] if len(end2)else end-h))
            events.append(e)
    out[mode]=events
Path('timing.json').write_text(json.dumps(out,indent=1)+'\n')
