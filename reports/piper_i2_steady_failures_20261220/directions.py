"""Directional asymmetry on approach. Compare initial travel at equal outward distance."""
from common_steady import *
from geometry import get_train,pct

def first_span(x,r,a,z):
    end=next((i for i in range(a,z) if x[a,1]-x[i,1]>=50),None)
    if end is None:return None
    d=x[end]-x[a]
    elev=np.degrees(np.arcsin(np.clip(r[[a,end],2,2],-1.,1.)))
    return dict(n=int(end-a),travel=rnd(d,3),turn=rnd(ang(r[a],r[end]),3),
                tool_elevation_change=rnd(elev[1]-elev[0],3))

def audit():
    q,x,starts,edges,tt=get_train()
    r=fk(q[:,:6])[1]
    ds=[]
    for a,z in edges[:,:2]:
        j=next((i for i in range(a,z) if q[i,6]<16),None)
        if j is not None:
            span=first_span(x,r,j,z)
            if span:ds.append(span)
    ref=Trial(7)
    out=[]
    for i in range(8):
        b=Trial(i)
        ids=np.flatnonzero((b.x[:b.c,1]>=130)&(b.x[:b.c,1]<=170))
        refx=ref.x[[ref.depth(y) for y in b.x[ids,1]],0]
        err=b.x[ids,0]-refx
        new=b.pred[ids,0]-refx
        def count(m):
            return [int(np.sum(m&(abs(new)<abs(err)))),int(m.sum())]
        k=load_at(b)
        held=None
        if k is not None:
            e=opened(b,k)
            held=first_span(b.x,b.r,k,e)
            if held:
                n=held['n']
                held.update(final_index=k+n,loaded_samples=int(np.sum(b.amps[k:k+n]<-800)),
                            min_width=rnd(b.q[k:k+n,6].min(),3))
        out.append(dict(id=i,lower_x=count(err<-5),higher_x=count(err>5),
              pos_delta_to_close=rnd(b.x[b.c]-b.x[b.depth(160)]),
              x_vs_m7=rnd([b.x[b.depth(160),0]-ref.x[ref.depth(160),0],
                        b.x[b.c,0]-ref.x[ref.c,0]]+
                        ([] if k is None else [b.x[k,0]-ref.x[load_at(ref),0]]),3),
              closure_displacement=None if k is None else rnd(b.x[k]-b.x[b.c],3),first_50=held))
    return dict(demo_proxy_n=len(ds),travel=pct([d['travel'] for d in ds]),
                turn=pct([d['turn'] for d in ds]),elevation=pct([d['tool_elevation_change'] for d in ds]),records=out)
if __name__=='__main__':show(audit())
