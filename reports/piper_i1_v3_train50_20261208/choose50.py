"""Select only train. Each excluded trial has a retained close neighbour."""
import math
def choose(rows):
    assert len(rows)==61 and [a['row'] for a in rows]==list(range(61))
    keep={43,51} # reference poses already used in the field audit
    skipped={}
    for step in range(11):
        options=[]
        for j,a in enumerate(rows):
            if j in keep or j in skipped or any(a[k] for k in ('hits','rare','left')):continue
            if a['n_usable']<10 or a['median_dx']>12:continue
            for k,b in enumerate(rows):
                if k==j or k in skipped or b['n_usable']<9:continue
                p=math.dist(a['xy'],b['xy'])
                q=max(abs(x-y) for x,y in zip(a['q0'],b['q0']))
                if p<=1 and q<=5:
                    options.append((math.hypot(p,q/5),j,k,p,q))
        _,j,k,p,q=min(options)
        skipped[j]=dict(row=j,id=rows[j]['id'],retained_row=k,retained_id=rows[k]['id'],distance_px=round(p,4),max_axis_deg=round(q,4))
        keep.add(k)
    assert len(skipped)==11 and not keep.intersection(skipped)
    return skipped
